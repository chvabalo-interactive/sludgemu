// dxil.dll validation and the D3D12 harness of the DXIL tests (see dxil_test_gpu.h).

#include "dxil_test_gpu.h"

#include <stdio.h>
#include <string.h>

#include "shader/dxil/dxil_container.h"

// A blob over memory we own, for the validator.
struct MemoryBlob : IDxcBlob {
    void* data;
    SIZE_T size;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid == __uuidof(IUnknown) || iid == __uuidof(IDxcBlob)) {
            *out = this;
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    LPVOID STDMETHODCALLTYPE GetBufferPointer() override { return data; }
    SIZE_T STDMETHODCALLTYPE GetBufferSize() override { return size; }
};

DxcCreateInstanceProc dxc_entry(const wchar_t* dll) {
    HMODULE module = LoadLibraryW(dll);
    return module ? (DxcCreateInstanceProc)GetProcAddress(module, "DxcCreateInstance") : nullptr;
}

bool dxil_validate(IDxcValidator* validator, const char* what, DxilBytes& container, bool sign) {
    MemoryBlob blob;
    blob.data = container.data;
    blob.size = container.size;
    IDxcOperationResult* result = nullptr;
    HRESULT status = E_FAIL;
    UINT32 flags = sign ? DxcValidatorFlags_InPlaceEdit : DxcValidatorFlags_Default;
    if (SUCCEEDED(validator->Validate(&blob, flags, &result)) && result)
        result->GetStatus(&status);
    if (FAILED(status)) {
        IDxcBlobEncoding* errors = nullptr;
        if (result)
            result->GetErrorBuffer(&errors);
        printf("FAIL dxil: %s does not validate:\n%.*s\n", what, errors ? (int)errors->GetBufferSize() : 0,
               errors ? (const char*)errors->GetBufferPointer() : "");
        if (errors)
            errors->Release();
    }
    if (result)
        result->Release();
    return SUCCEEDED(status);
}

void signature_text(const void* container, usize size, const char* part, char* out, usize out_size) {
    out[0] = 0;
    const u8* p = nullptr;
    u32 part_size = 0;
    if (!dxil_container_part((const u8*)container, (u32)size, part, &p, &part_size) || part_size < 8)
        return;
    u32 rows = 0, first = 0;
    memcpy(&rows, p, 4);
    memcpy(&first, p + 4, 4);
    usize n = 0;
    for (u32 r = 0; r < rows && first + r * 32 + 32 <= part_size; r++) {
        const u8* e = p + first + r * 32;
        u32 f[6];
        memcpy(f, e, 24);
        const char* name = f[1] < part_size ? (const char*)p + f[1] : "?";
        int w = snprintf(out + n, out_size - n, "%s%u sv%u t%u r%u m%x rw%x\n", name, f[2], f[3], f[4], f[5],
                         e[24], e[25]);
        if (w < 0 || (usize)w >= out_size - n)
            return;
        n += (usize)w;
    }
}

void dxil_dump(const char* name, const DxilBytes& code) {
    char dir[MAX_PATH];
    DWORD n = GetEnvironmentVariableA("SLUDGE_DXIL_TEST_DUMP", dir, sizeof(dir));
    if (n == 0 || n >= sizeof(dir))
        return;
    char path[MAX_PATH + 64];
    snprintf(path, sizeof(path), "%s\\%s.dxil", dir, name);
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(code.data, 1, code.size, f);
        fclose(f);
    }
}

// --- device
// -------------------------------------------------------------------------------------------------

static void release(IUnknown* object) {
    if (object)
        object->Release();
}

static ID3D12Resource* make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                   D3D12_RESOURCE_STATES state, u32 bytes) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static void CALLBACK debug_cb(D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY sev, D3D12_MESSAGE_ID id,
                              LPCSTR desc, void*) {
    if (sev <= D3D12_MESSAGE_SEVERITY_WARNING)
        printf("D3D12[%d]: %s\n", (int)id, desc);
}

bool gpu_init(Gpu& g, const char** why) {
    memset(&g, 0, sizeof(g));
    char dbg[8];
    bool use_debug = GetEnvironmentVariableA("SLUDGE_TEST_GPU_DEBUG", dbg, sizeof(dbg)) && dbg[0] == '1';
    if (use_debug) {
        ID3D12Debug* debug = nullptr;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            debug->EnableDebugLayer();
            debug->Release();
        }
    }
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.device)))) {
        *why = "no D3D12 device";
        return false;
    }
    if (use_debug) {
        ID3D12InfoQueue1* iq = nullptr;
        if (SUCCEEDED(g.device->QueryInterface(IID_PPV_ARGS(&iq)))) {
            DWORD cookie = 0;
            iq->RegisterMessageCallback(debug_cb, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &cookie);
            iq->Release();
        }
    }
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_6};
    if (FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
        *why = "no shader model 6.6";
        return false;
    }
    D3D12_FEATURE_DATA_BYTECODE_BYPASS_HASH_SUPPORTED bypass = {};
    g.bypass = SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_BYTECODE_BYPASS_HASH_SUPPORTED, &bypass,
                                                       sizeof(bypass))) &&
               bypass.Supported;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0 = {};
    g.doubles = SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof(o0))) &&
                o0.DoublePrecisionFloatShaderOps;
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    if (SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1))) &&
        o1.WaveOps) {
        g.wave_min = (u8)(o1.WaveLaneCountMin < 255 ? o1.WaveLaneCountMin : 255);
        g.wave_max = (u8)(o1.WaveLaneCountMax < 255 ? o1.WaveLaneCountMax : 255);
        g.wave32 = o1.WaveLaneCountMin <= 32 && o1.WaveLaneCountMax >= 32;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    g.native16 = SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4))) &&
                 o4.Native16BitShaderOpsSupported;
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7 = {};
    g.mesh = SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7))) &&
             o7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    g.output = make_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COMMON, THREADS * 4);
    g.readback = make_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST, THREADS * 4);
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 2;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    g.info = make_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                         D3D12_RESOURCE_STATE_GENERIC_READ, THREADS * 4);
    if (!g.output || !g.readback || !g.info ||
        FAILED(g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue))) ||
        FAILED(
            g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator))) ||
        FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator, nullptr,
                                           IID_PPV_ARGS(&g.list))) ||
        FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence))) ||
        FAILED(g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.heap)))) {
        *why = "cannot create D3D12 objects";
        return false;
    }
    g.list->Close();
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
    uav.Format = DXGI_FORMAT_R32_TYPELESS;
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = THREADS;
    uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    D3D12_CPU_DESCRIPTOR_HANDLE slot = g.heap->GetCPUDescriptorHandleForHeapStart();
    g.device->CreateUnorderedAccessView(g.output, nullptr, &uav, slot);
    D3D12_SHADER_RESOURCE_VIEW_DESC null_texture = {};
    null_texture.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    null_texture.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    null_texture.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    null_texture.Texture2D.MipLevels = 1;
    slot.ptr += g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g.device->CreateShaderResourceView(nullptr, &null_texture, slot);
    u32* p = nullptr;
    if (FAILED(g.info->Map(0, nullptr, (void**)&p))) {
        *why = "cannot map the upload buffer";
        return false;
    }
    for (u32 i = 0; i < THREADS; i++)
        p[i] = INFO_VALUE(i);
    g.info->Unmap(0, nullptr);
    return true;
}

void gpu_release(Gpu& g) {
    release(g.heap);
    release(g.info);
    release(g.readback);
    release(g.output);
    release(g.fence);
    release(g.list);
    release(g.allocator);
    release(g.queue);
    release(g.device);
}

static ID3D12RootSignature* make_root(Gpu& g, const D3D12_ROOT_PARAMETER1* params, u32 count,
                                      D3D12_ROOT_SIGNATURE_FLAGS flags,
                                      const D3D12_STATIC_SAMPLER_DESC* sampler = nullptr) {
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs = {};
    rs.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rs.Desc_1_1.NumParameters = count;
    rs.Desc_1_1.pParameters = params;
    rs.Desc_1_1.Flags = flags;
    rs.Desc_1_1.NumStaticSamplers = sampler ? 1 : 0;
    rs.Desc_1_1.pStaticSamplers = sampler;
    ID3DBlob* blob = nullptr;
    ID3D12RootSignature* root = nullptr;
    if (SUCCEEDED(D3D12SerializeVersionedRootSignature(&rs, &blob, nullptr)))
        g.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                      IID_PPV_ARGS(&root));
    release(blob);
    return root;
}

static void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* r, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER rb = {};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = r;
    rb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    rb.Transition.StateBefore = before;
    rb.Transition.StateAfter = after;
    list->ResourceBarrier(1, &rb);
}

// Closes the list, runs it and waits; false if the GPU did not finish.
static bool execute_and_wait(Gpu& g) {
    g.list->Close();
    ID3D12CommandList* lists[] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    g.queue->Signal(g.fence, ++g.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g.fence->SetEventOnCompletion(g.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    u64 completed = g.fence->GetCompletedValue();
    return completed != UINT64_MAX && completed >= g.fence_value;
}

bool run_compute(Gpu& g, const char* what, const DxilBytes& code, Binding binding, const u32* constants,
                 u32* out) {
    D3D12_ROOT_PARAMETER1 params[2] = {};
    u32 count = 0;
    D3D12_ROOT_SIGNATURE_FLAGS flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    D3D12_STATIC_SAMPLER_DESC sampler = {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.RegisterSpace = 102;
    if (binding == BIND_HEAP) {
        flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    } else if (binding == BIND_SAMPLE) {
        flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].Descriptor.RegisterSpace = 101;
        count = 2;
    } else {
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        count = 1;
        if (binding == BIND_ROOT_UAV_AND_CONSTANTS) {
            params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[1].Constants.RegisterSpace = 100;
            params[1].Constants.Num32BitValues = 8;
            count = 2;
        }
    }
    ID3D12RootSignature* root =
        make_root(g, params, count, flags, binding == BIND_SAMPLE ? &sampler : nullptr);
    if (!root) {
        printf("FAIL dxil: %s: cannot create the root signature\n", what);
        return false;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root;
    pd.CS.pShaderBytecode = code.data;
    pd.CS.BytecodeLength = code.size;
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
    if (FAILED(hr)) {
        printf("FAIL dxil: %s: pipeline creation failed (0x%08lx)\n", what, (unsigned long)hr);
        release(root);
        return false;
    }
    g.allocator->Reset();
    g.list->Reset(g.allocator, pso);
    barrier(g.list, g.output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (binding == BIND_HEAP || binding == BIND_SAMPLE)
        g.list->SetDescriptorHeaps(1, &g.heap);
    g.list->SetComputeRootSignature(root);
    if (binding == BIND_SAMPLE) {
        g.list->SetComputeRootUnorderedAccessView(0, g.output->GetGPUVirtualAddress());
        g.list->SetComputeRootShaderResourceView(1, g.info->GetGPUVirtualAddress());
    } else if (binding != BIND_HEAP) {
        g.list->SetComputeRootUnorderedAccessView(0, g.output->GetGPUVirtualAddress());
        if (binding == BIND_ROOT_UAV_AND_CONSTANTS)
            g.list->SetComputeRoot32BitConstants(1, 8, constants, 0);
    }
    g.list->Dispatch(1, 1, 1);
    barrier(g.list, g.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    g.list->CopyResource(g.readback, g.output);
    barrier(g.list, g.output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    bool finished = execute_and_wait(g);
    release(pso);
    release(root);
    if (!finished) {
        HRESULT reason = g.device->GetDeviceRemovedReason();
        printf("FAIL dxil: %s: the GPU did not finish (removed reason 0x%08lx)\n", what, (unsigned long)reason);
        return false;
    }
    u32* p = nullptr;
    D3D12_RANGE range = {0, THREADS * 4};
    HRESULT map_hr = g.readback->Map(0, &range, (void**)&p);
    if (FAILED(map_hr)) {
        printf("FAIL dxil: %s: readback Map failed (0x%08lx, removed 0x%08lx)\n", what, (unsigned long)map_hr,
               (unsigned long)g.device->GetDeviceRemovedReason());
        return false;
    }
    memcpy(out, p, THREADS * 4);
    D3D12_RANGE none = {0, 0};
    g.readback->Unmap(0, &none);
    return true;
}

bool make_graphics_pipeline(Gpu& g, const DxilBytes& vs, const DxilBytes& ps, bool depth) {
    ID3D12RootSignature* root =
        make_root(g, nullptr, 0, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT);
    if (!root)
        return false;
    D3D12_INPUT_ELEMENT_DESC input = {
        "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root;
    pd.VS = {vs.data, vs.size};
    pd.PS = {ps.data, ps.size};
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = 0xFFFFFFFFu;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.InputLayout = {&input, 1};
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pd.SampleDesc.Count = 1;
    if (depth) {
        pd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        pd.DepthStencilState.DepthEnable = TRUE;
        pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        pd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    }
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = g.device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso));
    if (FAILED(hr))
        printf("FAIL dxil: graphics pipeline creation failed (0x%08lx)\n", (unsigned long)hr);
    release(pso);
    release(root);
    return SUCCEEDED(hr);
}

// A mesh + pixel pipeline with one render target of `format`; null if the runtime refuses it.
static ID3D12PipelineState* create_mesh_pipeline(Gpu& g, const void* ms, usize ms_size, const void* ps,
                                                 usize ps_size, ID3D12RootSignature* root,
                                                 DXGI_FORMAT format) {
    ID3D12Device2* device2 = nullptr;
    if (FAILED(g.device->QueryInterface(IID_PPV_ARGS(&device2))))
        return nullptr;
    // Subobjects are pointer-aligned: the type, then the payload.
    struct alignas(void*) RootSub {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        ID3D12RootSignature* root;
    };
    struct alignas(void*) ShaderSub {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        D3D12_SHADER_BYTECODE code;
    };
    struct alignas(void*) TargetsSub {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        D3D12_RT_FORMAT_ARRAY formats;
    };
    struct alignas(void*) RasterSub {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        D3D12_RASTERIZER_DESC desc;
    };
    struct Stream {
        RootSub root;
        ShaderSub ms;
        ShaderSub ps;
        TargetsSub targets;
        RasterSub raster;
    } stream = {};
    stream.root.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE;
    stream.root.root = root;
    stream.ms.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
    stream.ms.code = {ms, ms_size};
    stream.ps.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS;
    stream.ps.code = {ps, ps_size};
    stream.targets.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS;
    stream.targets.formats.NumRenderTargets = 1;
    stream.targets.formats.RTFormats[0] = format;
    stream.raster.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
    stream.raster.desc.FillMode = D3D12_FILL_MODE_SOLID;
    stream.raster.desc.CullMode = D3D12_CULL_MODE_NONE;
    stream.raster.desc.DepthClipEnable = TRUE;
    D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof(stream), &stream};
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = root ? device2->CreatePipelineState(&sd, IID_PPV_ARGS(&pso)) : E_FAIL;
    if (FAILED(hr))
        printf("FAIL dxil: mesh pipeline creation failed (0x%08lx)\n", (unsigned long)hr);
    release(device2);
    return pso;
}

bool make_mesh_pipeline(Gpu& g, const DxilBytes& ms, const DxilBytes& ps) {
    ID3D12RootSignature* root = make_root(g, nullptr, 0, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    ID3D12PipelineState* pso =
        create_mesh_pipeline(g, ms.data, ms.size, ps.data, ps.size, root, DXGI_FORMAT_R8G8B8A8_UNORM);
    bool ok = pso != nullptr;
    release(pso);
    release(root);
    return ok;
}

bool run_mesh(Gpu& g, const char* what, const DxilBytes& ms, const DxilBytes& ps, f32* pixels) {
    MeshDraw d = {};
    d.ms = ms.data;
    d.ms_size = ms.size;
    d.ps = ps.data;
    d.ps_size = ps.size;
    d.groups = 1;
    d.size = MESH_TARGET_SIZE;
    return draw_mesh(g, what, d, pixels);
}

bool draw_mesh(Gpu& g, const char* what, const MeshDraw& d, f32* pixels) {
    const u32 size = d.size;
    const u32 pitch = ALIGN_UP(size * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    D3D12_ROOT_PARAMETER1 user = {};
    user.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    user.Constants.Num32BitValues = d.user_dwords;
    user.Constants.RegisterSpace = 100;
    user.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    ID3D12RootSignature* root = make_root(g, &user, d.user_dwords ? 1 : 0, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    ID3D12PipelineState* pso =
        create_mesh_pipeline(g, d.ms, d.ms_size, d.ps, d.ps_size, root, DXGI_FORMAT_R32G32B32A32_FLOAT);
    ID3D12GraphicsCommandList6* list6 = nullptr;
    ID3D12Resource* target = nullptr;
    ID3D12Resource* readback = make_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                           D3D12_RESOURCE_STATE_COPY_DEST, pitch * size);
    ID3D12DescriptorHeap* rtv_heap = nullptr;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = size;
    td.Height = size;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = 1;
    bool ok = pso && readback && size <= 64 && d.user_dwords <= 64 &&
              SUCCEEDED(g.list->QueryInterface(IID_PPV_ARGS(&list6))) &&
              SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                          D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                                          IID_PPV_ARGS(&target))) &&
              SUCCEEDED(g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap)));
    if (!ok) {
        printf("FAIL dxil: %s: cannot set up the mesh draw\n", what);
    } else {
        D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        g.device->CreateRenderTargetView(target, nullptr, rtv);
        g.allocator->Reset();
        g.list->Reset(g.allocator, pso);
        g.list->SetGraphicsRootSignature(root);
        if (d.user_dwords)
            g.list->SetGraphicsRoot32BitConstants(0, d.user_dwords, d.user, 0);
        static const f32 k_clear[4] = {};
        g.list->ClearRenderTargetView(rtv, k_clear, 0, nullptr);
        g.list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        D3D12_VIEWPORT viewport = {0, 0, (f32)size, (f32)size, 0, 1};
        D3D12_RECT scissor = {0, 0, (LONG)size, (LONG)size};
        g.list->RSSetViewports(1, &viewport);
        g.list->RSSetScissorRects(1, &scissor);
        list6->DispatchMesh(d.groups, 1, 1);
        barrier(g.list, target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst = {};
        dst.pResource = readback;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32B32A32_FLOAT, size, size, 1, pitch};
        D3D12_TEXTURE_COPY_LOCATION src = {};
        src.pResource = target;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        ok = execute_and_wait(g);
        if (!ok)
            printf("FAIL dxil: %s: the GPU did not finish\n", what);
        u8* p = nullptr;
        D3D12_RANGE range = {0, pitch * size};
        if (ok && SUCCEEDED(readback->Map(0, &range, (void**)&p))) {
            for (u32 y = 0; y < size; y++)
                memcpy(pixels + y * size * 4, p + y * pitch, size * 16);
            D3D12_RANGE none = {0, 0};
            readback->Unmap(0, &none);
        } else {
            ok = false;
        }
    }
    release(rtv_heap);
    release(target);
    release(readback);
    release(list6);
    release(pso);
    release(root);
    return ok;
}

// Copies texture `src` (one subresource, `bytes_per_texel` per texel) to `readback` at `offset` with rows of
// D3D12_TEXTURE_DATA_PITCH_ALIGNMENT bytes.
static void copy_to_readback(Gpu& g, ID3D12Resource* src, DXGI_FORMAT format, ID3D12Resource* readback,
                             u64 offset) {
    const u32 size = DRAW_TARGET_SIZE;
    D3D12_TEXTURE_COPY_LOCATION dst = {};
    dst.pResource = readback;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Offset = offset;
    dst.PlacedFootprint.Footprint = {format, size, size, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION from = {};
    from.pResource = src;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &from, nullptr);
}

static ID3D12Resource* make_texture(Gpu& g, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags,
                                    D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td = {};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = DRAW_TARGET_SIZE;
    td.Height = DRAW_TARGET_SIZE;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = format;
    td.SampleDesc.Count = 1;
    td.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, state, clear,
                                                 IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

bool run_draw(Gpu& g, const char* what, const DrawSetup& d, D3D12_SHADER_BYTECODE vs,
              D3D12_SHADER_BYTECODE ps, f32* pixels, f32* depth) {
    const u32 size = DRAW_TARGET_SIZE;
    const u32 pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT; // >= size * 16 bytes
    const u64 target_bytes = (u64)pitch * size;
    D3D12_ROOT_PARAMETER1 params[2] = {};
    u32 param_count = 0;
    if (d.constant_count) {
        D3D12_ROOT_PARAMETER1& p = params[param_count++];
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants.Num32BitValues = d.constant_count;
        p.Constants.RegisterSpace = 100;
    }
    D3D12_ROOT_PARAMETER1& shadow = params[param_count++];
    shadow.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    shadow.Descriptor.RegisterSpace = 101;
    shadow.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    ID3D12RootSignature* root = make_root(g, params, param_count,
                                          D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
                                              D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root;
    pd.VS = vs;
    pd.PS = ps;
    pd.GS = d.gs;
    for (u32 i = 0; i < DRAW_MAX_TARGETS; i++)
        pd.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = 0xFFFFFFFFu;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.InputLayout = {d.elements, d.element_count};
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = d.targets;
    for (u32 i = 0; i < d.targets; i++)
        pd.RTVFormats[i] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    pd.SampleDesc.Count = 1;
    if (d.depth) {
        pd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        pd.DepthStencilState.DepthEnable = TRUE;
        pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        pd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    }
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = root ? g.device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso)) : E_FAIL;
    if (FAILED(hr)) {
        printf("FAIL draw: %s: graphics pipeline creation failed (0x%08lx)\n", what, (unsigned long)hr);
        release(root);
        return false;
    }
    ID3D12Resource* targets[DRAW_MAX_TARGETS] = {};
    ID3D12Resource* depth_target = nullptr;
    ID3D12Resource* buffers[2] = {};
    ID3D12Resource* readback =
        make_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST, target_bytes * (DRAW_MAX_TARGETS + 1));
    ID3D12DescriptorHeap* rtv_heap = nullptr;
    ID3D12DescriptorHeap* dsv_heap = nullptr;
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = DRAW_MAX_TARGETS;
    bool ok = readback && SUCCEEDED(g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap)));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    hd.NumDescriptors = 1;
    ok = ok && SUCCEEDED(g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsv_heap)));
    for (u32 i = 0; i < d.targets && ok; i++)
        ok = (targets[i] =
                  make_texture(g, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                               D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr)) != nullptr;
    D3D12_CLEAR_VALUE depth_clear = {};
    depth_clear.Format = DXGI_FORMAT_D32_FLOAT;
    depth_clear.DepthStencil.Depth = 1.0f;
    if (d.depth && ok)
        ok = (depth_target = make_texture(g, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                                          D3D12_RESOURCE_STATE_DEPTH_WRITE, &depth_clear)) != nullptr;
    for (u32 s = 0; s < 2 && ok; s++) {
        if (!d.vertices[s])
            continue;
        buffers[s] = make_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                 D3D12_RESOURCE_STATE_GENERIC_READ, d.vertex_bytes[s]);
        void* p = nullptr;
        ok = buffers[s] && SUCCEEDED(buffers[s]->Map(0, nullptr, &p));
        if (ok) {
            memcpy(p, d.vertices[s], d.vertex_bytes[s]);
            buffers[s]->Unmap(0, nullptr);
        }
    }
    if (!ok) {
        printf("FAIL draw: %s: cannot set up the draw\n", what);
    } else {
        u32 rtv_step = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[DRAW_MAX_TARGETS];
        for (u32 i = 0; i < d.targets; i++) {
            rtvs[i] = rtv_heap->GetCPUDescriptorHandleForHeapStart();
            rtvs[i].ptr += (SIZE_T)i * rtv_step;
            g.device->CreateRenderTargetView(targets[i], nullptr, rtvs[i]);
        }
        D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
        if (d.depth)
            g.device->CreateDepthStencilView(depth_target, nullptr, dsv);
        g.allocator->Reset();
        g.list->Reset(g.allocator, pso);
        g.list->SetDescriptorHeaps(1, &g.heap);
        g.list->SetGraphicsRootSignature(root);
        u32 at = 0;
        if (d.constant_count)
            g.list->SetGraphicsRoot32BitConstants(at++, d.constant_count, d.constants, 0);
        g.list->SetGraphicsRootShaderResourceView(at, g.info->GetGPUVirtualAddress());
        static const f32 k_clear[4] = {DRAW_CLEAR, DRAW_CLEAR, DRAW_CLEAR, DRAW_CLEAR};
        for (u32 i = 0; i < d.targets; i++)
            g.list->ClearRenderTargetView(rtvs[i], k_clear, 0, nullptr);
        if (d.depth)
            g.list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        g.list->OMSetRenderTargets(d.targets, d.targets ? rtvs : nullptr, FALSE, d.depth ? &dsv : nullptr);
        D3D12_VIEWPORT viewport = {0, 0, (f32)size, (f32)size, 0, 1};
        D3D12_RECT scissor = {0, 0, (LONG)size, (LONG)size};
        g.list->RSSetViewports(1, &viewport);
        g.list->RSSetScissorRects(1, &scissor);
        D3D12_VERTEX_BUFFER_VIEW views[2] = {};
        for (u32 s = 0; s < 2; s++)
            if (buffers[s])
                views[s] = {buffers[s]->GetGPUVirtualAddress(), d.vertex_bytes[s], d.strides[s]};
        g.list->IASetVertexBuffers(0, 2, views);
        g.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        g.list->DrawInstanced(d.vertex_count, d.instance_count ? d.instance_count : 1, 0, 0);
        for (u32 i = 0; i < d.targets; i++) {
            barrier(g.list, targets[i], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy_to_readback(g, targets[i], DXGI_FORMAT_R32G32B32A32_FLOAT, readback, target_bytes * i);
        }
        if (d.depth) {
            barrier(g.list, depth_target, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy_to_readback(g, depth_target, DXGI_FORMAT_R32_FLOAT, readback,
                             target_bytes * DRAW_MAX_TARGETS);
        }
        ok = execute_and_wait(g);
        if (!ok)
            printf("FAIL draw: %s: the GPU did not finish\n", what);
        u8* p = nullptr;
        D3D12_RANGE range = {0, (SIZE_T)(target_bytes * (DRAW_MAX_TARGETS + 1))};
        if (ok && SUCCEEDED(readback->Map(0, &range, (void**)&p))) {
            for (u32 i = 0; i < d.targets; i++)
                for (u32 y = 0; y < size; y++)
                    memcpy(pixels + (i * size + y) * size * 4, p + target_bytes * i + y * pitch, size * 16);
            for (u32 y = 0; d.depth && depth && y < size; y++)
                memcpy(depth + y * size, p + target_bytes * DRAW_MAX_TARGETS + y * pitch, size * 4);
            D3D12_RANGE none = {0, 0};
            readback->Unmap(0, &none);
        } else {
            ok = false;
        }
    }
    for (u32 i = 0; i < DRAW_MAX_TARGETS; i++)
        release(targets[i]);
    release(depth_target);
    release(buffers[0]);
    release(buffers[1]);
    release(rtv_heap);
    release(dsv_heap);
    release(readback);
    release(pso);
    release(root);
    return ok;
}
