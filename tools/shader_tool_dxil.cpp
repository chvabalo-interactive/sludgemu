// shader_tool dxil-all: the direct DXIL path (IR front end -> ir_optimize -> dxil_from_ir) over runtime
// dumps' programs, checked by dxil.dll's validator and measured against the HLSL + DXC path.
//
//   shader_tool dxil-all <sources> [out dir] [--stages cvpm] [--dxc] [--pso] [-r <runs>] [-v]
//
// <sources>: dump directories (<key>.bin + <key>.info) and "@<list>" files (a line per program: its
// path without extension), separated by ';'; a key found twice counts once. --stages picks the programs by
// stage: c compute, v vertex, p pixel, m mesh (default: all). For every program:
// - translation time (shader_translate_ir: front end + ir_optimize) and lowering time (dxil_from_ir),
//   the best of -r runs (default 1);
// - the container's size, dxil.dll validation (errors grouped by message, operands left out);
// - --dxc: time HLSL translation and DXC -O3 compilation separately, and measure the output size. For
//   vertex, pixel and mesh programs, the input and output
//   signatures (ISG1, OSG1) compared byte for byte with DXC's, which a stage linking with a DXC-compiled one
//   needs (differences only in the usage masks DXC derives from what its optimizer leaves are counted
//   apart; a mesh program whose output signature differs at all fails the run);
// - --pso: CreateComputePipelineState on the Agility device with the emulator's root signature for the
//   program (mesh programs: a mesh + pixel pipeline whose pixel shader, compiled by DXC, reads every
//   vertex output), for our container and (with --dxc) DXC's, one after the other per program (alternating
//   which goes first), after two throwaway pipelines that take the driver's start-up (with --dxc). The
//   driver caches compiled pipelines per executable: copy shader_tool.exe to a new name for cold numbers.
//   It also shares work between nearly identical programs within a process (the second of our and DXC's
//   container for a small program can take half the time): --pso-ours and --pso-dxc create only one
//   kind, for runs in separate processes whose numbers don't depend on each other. With a device, our
//   containers carry the hash the emulator gives them there (bypass where the runtime takes it).
// - --pso with vertex and pixel programs (needs --dxc): graphics pipelines from pairs of them that a runtime
//   pipeline could hold (the same root layout, the vertex shader exporting exactly the parameters the pixel
//   shader reads), a stratified sample of up to --pairs of them (default 200) across the pixel shaders'
//   sizes, with the output formats the pixel shader's export formats ask for: our pair and DXC's timed as
//   above, and both mixed pairs (our vertex shader with DXC's pixel shader and the other way round), which
//   the runtime must accept wherever it accepts DXC's.
// -v prints each program that fails a step, with the reason.
// The out dir gets <key>.dxil (ours), <key>.dxc.dxil, <key>.txt (validator messages of invalid ones) and
// dxil_all.csv (a row per program).
//
// dxil.dll, dxcompiler.dll and D3D12\ (the Agility runtime) are copied next to shader_tool.exe.

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "shader/dxil/dxil_container.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"

// --- helpers -----------------------------------------------------------------------------------------

static u8* read_whole_file(const char* path, u32* size) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return nullptr;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    u8* data = (u8*)malloc((usize)n + 4);
    if (data && fread(data, 1, (usize)n, f) != (usize)n) {
        free(data);
        data = nullptr;
    }
    fclose(f);
    *size = (u32)n;
    return data;
}

static void write_whole_file(const char* path, const void* data, usize size) {
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(data, 1, size, f);
        fclose(f);
    }
}

// <path>.info and <path>.bin of a runtime dump; older builds' infos are shorter (what they lack is zero).
static bool load_program(const char* path, ShaderInfo* info, u8** code, u32* size) {
    char name[MAX_PATH + 8];
    snprintf(name, sizeof(name), "%s.info", path);
    u32 info_size = 0;
    u8* info_bytes = read_whole_file(name, &info_size);
    snprintf(name, sizeof(name), "%s.bin", path);
    *code = read_whole_file(name, size);
    bool ok = info_bytes && *code && info_size >= offsetof(ShaderInfo, flat_remap) &&
              info_size <= sizeof(ShaderInfo);
    if (ok) {
        memset(info, 0, sizeof(*info));
        memcpy(info, info_bytes, info_size);
    } else {
        free(*code);
        *code = nullptr;
    }
    free(info_bytes);
    return ok;
}

static f64 milliseconds_now() {
    static LARGE_INTEGER frequency;
    if (!frequency.QuadPart)
        QueryPerformanceFrequency(&frequency);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (f64)now.QuadPart * 1e3 / (f64)frequency.QuadPart;
}

template <typename T> static void release_com(T*& object) {
    if (object)
        object->Release();
    object = nullptr;
}

// Opts the process and this thread out of execution-speed throttling: on hybrid CPUs, efficiency mode
// runs compiles (ours, DXC's, the driver's) several times slower, and the timings would measure that.
static void full_speed() {
    PROCESS_POWER_THROTTLING_STATE p = {PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &p, sizeof(p));
    THREAD_POWER_THROTTLING_STATE t = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                       THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t));
}

// --- program list ------------------------------------------------------------------------------------

struct ProgramList {
    char (*paths)[MAX_PATH]; // "<dir>\<key>"
    u32 count, capacity;
    u64 seen[1 << 16]; // open addressing over the keys' FNV-1a hashes (0 = empty)
};

static u64 hash_key(const char* key) {
    u64 h = 0xcbf29ce484222325ull;
    for (const char* p = key; *p; p++)
        h = (h ^ (u8)*p) * 0x100000001b3ull;
    return h ? h : 1;
}

// Adds the program at `path` unless its key (the file name) is already listed.
static void add_program(ProgramList* list, const char* path) {
    const char* key = path;
    for (const char* p = path; *p; p++)
        if (*p == '\\' || *p == '/')
            key = p + 1;
    u64 h = hash_key(key);
    u32 slot = (u32)h & (ARRAY_COUNT(list->seen) - 1);
    while (list->seen[slot] && list->seen[slot] != h)
        slot = (slot + 1) & (ARRAY_COUNT(list->seen) - 1);
    if (list->seen[slot] || list->count + 1 >= ARRAY_COUNT(list->seen) / 2)
        return;
    if (list->count == list->capacity) {
        u32 grown = list->capacity ? list->capacity * 2 : 1024;
        void* p = realloc(list->paths, (usize)grown * MAX_PATH);
        if (!p)
            return;
        list->paths = (char (*)[MAX_PATH])p;
        list->capacity = grown;
    }
    list->seen[slot] = h;
    snprintf(list->paths[list->count++], MAX_PATH, "%s", path);
}

static void add_source(ProgramList* list, const char* source) {
    if (source[0] == '@') {
        FILE* f = fopen(source + 1, "r");
        if (!f) {
            fprintf(stderr, "cannot open %s\n", source + 1);
            return;
        }
        char line[MAX_PATH];
        while (fgets(line, sizeof(line), f)) {
            usize l = strlen(line);
            while (l && (line[l - 1] == '\n' || line[l - 1] == '\r' || line[l - 1] == ' '))
                line[--l] = 0;
            if (l)
                add_program(list, line);
        }
        fclose(f);
        return;
    }
    char pattern[MAX_PATH + 8];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", source);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "no programs in %s\n", source);
        return;
    }
    do {
        char path[MAX_PATH];
        snprintf(path, sizeof(path), "%s\\%.16s", source, fd.cFileName);
        add_program(list, path);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
}

// --- validation --------------------------------------------------------------------------------------

// A blob over memory we own, for dxil.dll.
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

static DxcCreateInstanceProc dxc_entry(const wchar_t* dll) {
    HMODULE module = LoadLibraryW(dll);
    return module ? (DxcCreateInstanceProc)GetProcAddress(module, "DxcCreateInstance") : nullptr;
}

// Validates a container with dxil.dll. False if invalid, with the validator's text in `messages`
// (malloc'd, the caller frees it).
static bool validate_dxil(IDxcValidator* validator, const DxilBytes& code, char** messages) {
    *messages = nullptr;
    MemoryBlob blob;
    blob.data = code.data;
    blob.size = code.size;
    IDxcOperationResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(validator->Validate(&blob, DxcValidatorFlags_Default, &result)) && result)
        result->GetStatus(&status);
    if (FAILED(status)) {
        IDxcBlobEncoding* errors = nullptr;
        if (result)
            result->GetErrorBuffer(&errors);
        usize n = errors ? errors->GetBufferSize() : 0;
        *messages = (char*)malloc(n + 32);
        if (*messages) {
            if (n)
                memcpy(*messages, errors->GetBufferPointer(), n);
            else
                n = (usize)snprintf(*messages, 32, "error: validation failed");
            (*messages)[n] = 0;
        }
        release_com(errors);
    }
    release_com(result);
    return SUCCEEDED(status);
}

// Distinct messages with how many programs have each and the first one that does.
struct MessageCount {
    char text[160];
    char example[24];
    u32 count;
};

struct MessageTable {
    MessageCount entries[256];
    u32 used, dropped;
};

static void count_message(MessageTable* t, const char* text, const char* key) {
    u32 i = 0;
    while (i < t->used && strcmp(t->entries[i].text, text) != 0)
        i++;
    if (i == t->used) {
        if (t->used == ARRAY_COUNT(t->entries)) {
            t->dropped++;
            return;
        }
        MessageCount& e = t->entries[t->used++];
        snprintf(e.text, sizeof(e.text), "%s", text);
        snprintf(e.example, sizeof(e.example), "%s", key);
        e.count = 0;
    }
    t->entries[i].count++;
}

// Most frequent first.
static void print_messages(const MessageTable* t) {
    static bool shown[ARRAY_COUNT(MessageTable::entries)];
    memset(shown, 0, sizeof(shown));
    for (;;) {
        u32 best = ~0u;
        for (u32 i = 0; i < t->used; i++)
            if (!shown[i] && (best == ~0u || t->entries[i].count > t->entries[best].count))
                best = i;
        if (best == ~0u)
            break;
        shown[best] = true;
        printf("  %6u  %-100s %s\n", t->entries[best].count, t->entries[best].text, t->entries[best].example);
    }
    if (t->dropped)
        printf("  %6u  (more distinct messages than listed)\n", t->dropped);
}

// Counts each kind of validator error in `messages` once: the "error:" lines with their quoted operands
// (value names, instruction text) left out, so that errors group by what they are.
static void count_validator_errors(MessageTable* t, const char* messages, const char* key) {
    char seen[16][160];
    u32 seen_count = 0;
    for (const char* line = messages; line && *line;) {
        const char* end = line;
        while (*end && *end != '\n' && *end != '\r')
            end++;
        if (!strncmp(line, "error: ", 7) && strncmp(line, "error: validation errors", 24) != 0) {
            char text[160];
            usize n = 0;
            bool quoted = false;
            for (const char* p = line + 7; p < end && n + 4 < sizeof(text); p++) {
                if (*p == '\'') {
                    quoted = !quoted;
                    if (quoted) {
                        memcpy(text + n, "'*'", 3);
                        n += 3;
                    }
                } else if (!quoted) {
                    text[n++] = *p;
                }
            }
            text[n] = 0;
            u32 s = 0;
            while (s < seen_count && strcmp(seen[s], text) != 0)
                s++;
            if (s == seen_count && seen_count < ARRAY_COUNT(seen)) {
                snprintf(seen[seen_count++], sizeof(seen[0]), "%s", text);
                count_message(t, text, key);
            }
        }
        line = *end ? end + 1 : end;
    }
}

// --- DXC and the driver ------------------------------------------------------------------------------

// The DXC baseline: the HLSL front end's program compiled as the emulator compiles it.
static bool dxc_compile(IDxcCompiler3* compiler, const Text& hlsl, IDxcBlob** object, char* error,
                        u32 error_size, ShaderStage stage = SHADER_COMPUTE) {
    DxcBuffer source = {hlsl.data, hlsl.length, DXC_CP_UTF8};
    const wchar_t* profile = stage == SHADER_VERTEX  ? L"vs_6_6"
                             : stage == SHADER_PIXEL ? L"ps_6_6"
                             : stage == SHADER_MESH  ? L"ms_6_6"
                                                     : L"cs_6_6";
    const wchar_t* args[] = {
        L"-E", L"main", L"-T", profile, L"-O3", L"-HV", L"2021", L"-Qstrip_debug", L"-Qstrip_reflect"};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(compiler->Compile(&source, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    *object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(object), nullptr);
    if (!*object) {
        IDxcBlobUtf8* errors = nullptr;
        if (result)
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        snprintf(error, error_size, "dxc: %.120s", errors ? errors->GetStringPointer() : "failed");
        release_com(errors);
    }
    release_com(result);
    return *object != nullptr;
}

// The desktop root signature the emulator gives a compute program (hle/d3d12/root_signature.cpp): user
// data as root constants (b0 space100), root descriptors as root SRVs/UAVs (space100), the descriptor
// shadow (t0 space101), the program's inline samplers as static samplers (space103), and directly indexed
// heaps. Console static samplers (space102) are left out: they don't change what the programs declare.
static ID3D12RootSignature* program_root_signature(ID3D12Device* device, const ShaderInfo& info,
                                                   const TranslatedShader& t) {
    D3D12_ROOT_PARAMETER1 params[4 + SHADER_MAX_ROOT_PARAMETERS] = {};
    u32 count = 0, dwords = 0;
    u32 user_dwords = (info.user_sgprs + 3u) & ~3u; // programs read the user data as uint4s
    if (user_dwords) {
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants.Num32BitValues = user_dwords;
        p.Constants.RegisterSpace = 100;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        dwords += user_dwords;
    }
    for (u32 i = 0; i < info.parameter_count && i < SHADER_MAX_ROOT_PARAMETERS; i++) {
        const UserDataParameter& u = info.parameters[i];
        if (u.kind != USER_DATA_ROOT_CBV && u.kind != USER_DATA_ROOT_SRV && u.kind != USER_DATA_ROOT_UAV)
            continue;
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType =
            u.kind == USER_DATA_ROOT_UAV ? D3D12_ROOT_PARAMETER_TYPE_UAV : D3D12_ROOT_PARAMETER_TYPE_SRV;
        p.Descriptor.ShaderRegister = u.root_register;
        p.Descriptor.RegisterSpace = 100;
        p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        dwords += 2;
    }
    D3D12_ROOT_PARAMETER1& shadow = params[count++];
    shadow.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    shadow.Descriptor.RegisterSpace = SHADER_DESCRIPTOR_SHADOW_SPACE;
    shadow.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    shadow.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    dwords += 2;
    // The address directory's miss record and the directory, as the emulator declares them.
    for (u32 k = 0; k < 2; k++) {
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType = k == 0 ? D3D12_ROOT_PARAMETER_TYPE_UAV : D3D12_ROOT_PARAMETER_TYPE_SRV;
        p.Descriptor.ShaderRegister = 0;
        p.Descriptor.RegisterSpace = SHADER_DIRECTORY_SPACE;
        p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        dwords += 2;
    }
    if (dwords > 64) {
        fprintf(stderr, "root signature over the desktop limit (%u dwords)\n", dwords);
        return nullptr;
    }
    D3D12_STATIC_SAMPLER_DESC1 samplers[SHADER_MAX_INLINE_SAMPLERS] = {};
    u32 sampler_count =
        t.sampler_count < SHADER_MAX_INLINE_SAMPLERS ? t.sampler_count : SHADER_MAX_INLINE_SAMPLERS;
    for (u32 k = 0; k < sampler_count; k++) {
        const InlineSampler& in = t.samplers[k];
        D3D12_STATIC_SAMPLER_DESC1& d = samplers[k];
        d.Filter = (D3D12_FILTER)in.filter;
        d.AddressU = (D3D12_TEXTURE_ADDRESS_MODE)in.address[0];
        d.AddressV = (D3D12_TEXTURE_ADDRESS_MODE)in.address[1];
        d.AddressW = (D3D12_TEXTURE_ADDRESS_MODE)in.address[2];
        d.MipLODBias = in.mip_bias;
        d.MaxAnisotropy = in.max_anisotropy;
        d.ComparisonFunc = (D3D12_COMPARISON_FUNC)in.comparison;
        d.BorderColor = (D3D12_STATIC_BORDER_COLOR)in.border_color;
        d.MinLOD = in.min_lod;
        d.MaxLOD = in.max_lod;
        d.ShaderRegister = k;
        d.RegisterSpace = SHADER_INLINE_SAMPLER_SPACE;
        d.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        d.Flags = in.unnormalized ? D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES : D3D12_SAMPLER_FLAG_NONE;
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned = {};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
    versioned.Desc_1_2.NumParameters = count;
    versioned.Desc_1_2.pParameters = params;
    versioned.Desc_1_2.NumStaticSamplers = sampler_count;
    versioned.Desc_1_2.pStaticSamplers = samplers;
    versioned.Desc_1_2.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                               D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    ID3DBlob* blob = nullptr;
    ID3DBlob* error = nullptr;
    if (FAILED(D3D12SerializeVersionedRootSignature(&versioned, &blob, &error))) {
        fprintf(stderr, "root signature: %s\n", error ? (const char*)error->GetBufferPointer() : "?");
        release_com(error);
        return nullptr;
    }
    ID3D12RootSignature* rs = nullptr;
    device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs));
    release_com(blob);
    return rs;
}

// Creates a compute pipeline from `code`: the milliseconds it took, or -1 if the runtime refused it.
static f64 create_compute_pipeline(ID3D12Device* device, ID3D12RootSignature* rs, const void* code,
                                   usize size) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.CS = {code, size};
    ID3D12PipelineState* pso = nullptr;
    f64 t0 = milliseconds_now();
    HRESULT hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso));
    f64 elapsed = milliseconds_now() - t0;
    release_com(pso);
    if (FAILED(hr))
        fprintf(stderr, "pipeline creation failed (0x%08lx)\n", (unsigned long)hr);
    return SUCCEEDED(hr) ? elapsed : -1.0;
}

static ID3D12Device* create_device() {
    IDXGIFactory6* factory = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    ID3D12Device* device = nullptr;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) &&
        SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                      IID_PPV_ARGS(&adapter)))) {
        DXGI_ADAPTER_DESC1 desc = {};
        adapter->GetDesc1(&desc);
        if (SUCCEEDED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
            printf("device: %ls\n", desc.Description);
    }
    release_com(adapter);
    release_com(factory);
    return device;
}

// The first pipelines a process creates pay for the driver's compiler start-up (~5 ms for the first, ~25 ms
// more for the first one of an empty program), which would land on whichever programs come first: two
// throwaway pipelines from DXC (an empty program and a store) take it. Needs dxcompiler.dll (--dxc).
// Returns the empty program, which fits every root signature: dxil_all creates it with each program's
// root signature before the measured pipelines, because the first pipeline with a new root signature
// pays several milliseconds more, which would land on whichever container went first.
static IDxcBlob* warm_up_driver(ID3D12Device* device, IDxcCompiler3* compiler) {
    static const char* const k_programs[2] = {
        "[numthreads(32, 1, 1)] void main() {}",
        "RWByteAddressBuffer u : register(u0, space100);\n"
        "[numthreads(32, 1, 1)] void main(uint i : SV_GroupIndex) { u.Store(i * 4, i); }",
    };
    D3D12_ROOT_PARAMETER1 uav = {};
    uav.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    uav.Descriptor.RegisterSpace = 100;
    uav.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned = {};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    versioned.Desc_1_1.NumParameters = 1;
    versioned.Desc_1_1.pParameters = &uav;
    ID3DBlob* blob = nullptr;
    ID3D12RootSignature* rs = nullptr;
    if (SUCCEEDED(D3D12SerializeVersionedRootSignature(&versioned, &blob, nullptr)))
        device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs));
    release_com(blob);
    IDxcBlob* empty = nullptr;
    for (u32 i = 0; i < 2 && rs; i++) {
        Text source = {};
        source.put("%s", k_programs[i]);
        IDxcBlob* object = nullptr;
        char error[160];
        if (dxc_compile(compiler, source, &object, error, sizeof(error)))
            create_compute_pipeline(device, rs, object->GetBufferPointer(), object->GetBufferSize());
        else
            fprintf(stderr, "driver warm-up: %s\n", error);
        if (i == 0)
            empty = object;
        else
            release_com(object);
        source.release();
    }
    release_com(rs);
    return empty;
}

// --- mesh programs ---------------------------------------------------------------------------------------

// A pixel shader that reads every vertex output of a mesh program (`outputs`, declared as the program
// declares them, so that it links with any container that matches them) and writes their sum: the driver
// can't drop exports nothing reads.
static void mesh_pixel_shader_hlsl(const DxilSignature& outputs, Text* hlsl) {
    hlsl->put("struct Input {\n");
    for (u32 i = 0; i < outputs.count; i++) {
        const DxilSigElement& e = outputs.elements[i];
        static const char* const k_types[5] = {"float", "float", "float2", "float3", "float4"};
        hlsl->put("    %s%s v%u : %s%u;\n", e.kind == DXIL_SEM_POSITION ? "noperspective " : "",
                  k_types[e.cols], i, e.name, e.semantic_index);
    }
    hlsl->put("};\nfloat4 main(Input input) : SV_Target0 {\n    float4 r = 0.0f;\n");
    for (u32 i = 0; i < outputs.count; i++)
        if (outputs.elements[i].kind != DXIL_SEM_CLIP_DISTANCE &&
            outputs.elements[i].kind != DXIL_SEM_CULL_DISTANCE)
            hlsl->put("    r.%.*s += input.v%u;\n", (int)outputs.elements[i].cols, "xyzw", i);
    hlsl->put("    return r;\n}\n");
}

// Creates a mesh + pixel pipeline (one R8G8B8A8 target): the milliseconds it took, or -1 if refused.
static f64 create_mesh_pipeline(ID3D12Device* device, ID3D12RootSignature* rs, const void* ms, usize ms_size,
                                const void* ps, usize ps_size) {
    ID3D12Device2* device2 = nullptr;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&device2))))
        return -1.0;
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
    struct Stream {
        RootSub root;
        ShaderSub ms;
        ShaderSub ps;
        TargetsSub targets;
    } stream = {};
    stream.root = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, rs};
    stream.ms = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, {ms, ms_size}};
    stream.ps = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, {ps, ps_size}};
    stream.targets.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS;
    stream.targets.formats.NumRenderTargets = 1;
    stream.targets.formats.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof(stream), &stream};
    ID3D12PipelineState* pso = nullptr;
    f64 t0 = milliseconds_now();
    HRESULT hr = device2->CreatePipelineState(&sd, IID_PPV_ARGS(&pso));
    f64 elapsed = milliseconds_now() - t0;
    release_com(pso);
    release_com(device2);
    return SUCCEEDED(hr) ? elapsed : -1.0;
}

// --- report ------------------------------------------------------------------------------------------

// The CSV's stage column, by ShaderStage.
static const char* const k_stage_names[4] = {"vs", "ps", "cs", "ms"};

// One program's row of the report.
struct DxilRow {
    char key[24];
    u8 stage; // ShaderStage
    u32 isa_bytes;
    bool translated, lowered, valid;
    f64 front_ms, lower_ms; // shader_translate_ir (front end + ir_optimize), dxil_from_ir
    u32 dxil_bytes, instructions, blocks;
    f64 hlsl_ms, dxc_ms; // HLSL translation and DXC -O3, separately (0: not measured)
    u32 dxc_bytes;
    f64 pso_ms, pso_dxc_ms; // CreateComputePipelineState (0: not measured, -1: refused)
    u8 signatures;          // SIGNATURES_*
};

// How a vertex, pixel or mesh program's signatures compare with DXC's.
enum : u8 {
    SIGNATURES_NOT_COMPARED,
    SIGNATURES_EQUAL,
    SIGNATURES_USAGE, // equal but for usage masks (the components DXC's optimizer left read)
    SIGNATURES_DIFFER,
};

// Prints the rows of a signature part (ISG1/OSG1: count, offset, 32-byte rows, names).
static void print_signature(const char* what, const u8* p, u32 n) {
    u32 count = 0, at = 0;
    if (n >= 8) {
        memcpy(&count, p, 4);
        memcpy(&at, p + 4, 4);
    }
    printf("    %s:", what);
    for (u32 i = 0; i < count && at + i * 32 + 32 <= n; i++) {
        const u8* r = p + at + i * 32;
        u32 name, index, sv, type, reg;
        memcpy(&name, r + 4, 4);
        memcpy(&index, r + 8, 4);
        memcpy(&sv, r + 12, 4);
        memcpy(&type, r + 16, 4);
        memcpy(&reg, r + 20, 4);
        printf(" [%s%u sv%u t%u r%d m%x u%x]", name < n ? (const char*)p + name : "?", index, sv, type,
               (int)reg, r[24], r[25]);
    }
    printf("\n");
}

// Compares part `fourcc` of two containers: 0 equal, 1 equal but for the usage (read-write mask) bytes, 2
// different.
static u32 compare_part(const DxilBytes& ours, IDxcBlob* dxc, const char* fourcc, bool verbose) {
    const u8 *a = nullptr, *b = nullptr;
    u32 an = 0, bn = 0;
    bool ha = dxil_container_part(ours.data, ours.size, fourcc, &a, &an);
    bool hb =
        dxil_container_part((const u8*)dxc->GetBufferPointer(), (u32)dxc->GetBufferSize(), fourcc, &b, &bn);
    if (!ha && !hb)
        return 0;
    u32 result = 2;
    if (ha && hb && an == bn) {
        result = memcmp(a, b, an) == 0 ? 0 : 1;
        u32 count = 0;
        memcpy(&count, a, 4);
        for (u32 i = 0; i < an && result == 1; i++) {
            bool usage = i >= 8 && i < 8 + count * 32 && (i - 8) % 32 == 25;
            if (a[i] != b[i] && !usage)
                result = 2;
        }
    }
    if (verbose && result) {
        printf("  %s differs from DXC's:\n", fourcc);
        print_signature("ours", a, ha ? an : 0);
        print_signature("dxc ", b, hb ? bn : 0);
    }
    return result;
}

static int compare_f64(const void* a, const void* b) {
    f64 x = *(const f64*)a, y = *(const f64*)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static f64 sorted_percentile(const f64* sorted, u32 n, f64 q) {
    return n ? sorted[(u32)(q * (n - 1) + 0.5)] : 0.0;
}

typedef f64 (*RowValue)(const DxilRow&);
typedef bool (*RowFilter)(const DxilRow&);

// Total, median, p10, p90 and maximum of a column over the rows `filter` accepts.
static void print_column(const char* name, const DxilRow* rows, u32 count, f64* scratch, RowValue value,
                         RowFilter filter) {
    u32 n = 0;
    f64 sum = 0;
    for (u32 i = 0; i < count; i++)
        if (filter(rows[i])) {
            scratch[n] = value(rows[i]);
            sum += scratch[n++];
        }
    if (!n)
        return;
    qsort(scratch, n, sizeof(f64), compare_f64);
    printf("  %-30s %5u  total %11.1f  median %9.3f  p10 %9.3f  p90 %9.3f  max %9.2f\n", name, n, sum,
           sorted_percentile(scratch, n, 0.5), sorted_percentile(scratch, n, 0.1),
           sorted_percentile(scratch, n, 0.9), scratch[n - 1]);
}

static bool row_lowered(const DxilRow& r) {
    return r.lowered;
}
static bool row_compared(const DxilRow& r) {
    return r.valid && r.dxc_bytes;
}
static bool row_pso(const DxilRow& r) {
    return r.valid && r.pso_ms > 0;
}
static bool row_pso_dxc(const DxilRow& r) {
    return r.pso_dxc_ms > 0;
}
static bool row_pso_both(const DxilRow& r) {
    return r.valid && r.pso_ms > 0 && r.pso_dxc_ms > 0;
}
static f64 col_front(const DxilRow& r) {
    return r.front_ms;
}
static f64 col_lower(const DxilRow& r) {
    return r.lower_ms;
}
static f64 col_translate(const DxilRow& r) {
    return r.front_ms + r.lower_ms;
}
static f64 col_dxil_kb(const DxilRow& r) {
    return r.dxil_bytes / 1024.0;
}
static f64 col_instructions(const DxilRow& r) {
    return r.instructions;
}
static f64 col_hlsl_ms(const DxilRow& r) {
    return r.hlsl_ms;
}
static f64 col_dxc_ms(const DxilRow& r) {
    return r.dxc_ms;
}
static f64 col_dxc_kb(const DxilRow& r) {
    return r.dxc_bytes / 1024.0;
}
static f64 col_size_ratio(const DxilRow& r) {
    return (f64)r.dxil_bytes / r.dxc_bytes;
}
static f64 col_pso(const DxilRow& r) {
    return r.pso_ms;
}
static f64 col_pso_dxc(const DxilRow& r) {
    return r.pso_dxc_ms;
}
static f64 col_pso_ratio(const DxilRow& r) {
    return r.pso_ms / r.pso_dxc_ms;
}
static f64 col_pso_excess(const DxilRow& r) {
    return r.pso_ms - r.pso_dxc_ms;
}
static f64 col_size_excess(const DxilRow& r) {
    return (f64)r.dxil_bytes - (f64)r.dxc_bytes;
}

// The `limit` rows with the largest `value` among those `filter` accepts.
static void print_worst(const char* title, const DxilRow* rows, u32 count, RowValue value, RowFilter filter,
                        u32 limit) {
    printf("\n%s:\n", title);
    u32 picked[32];
    u32 n = 0;
    for (; n < limit && n < ARRAY_COUNT(picked); n++) {
        u32 best = ~0u;
        for (u32 i = 0; i < count; i++) {
            if (!filter(rows[i]))
                continue;
            bool taken = false;
            for (u32 k = 0; k < n && !taken; k++)
                taken = picked[k] == i;
            if (!taken && (best == ~0u || value(rows[i]) > value(rows[best])))
                best = i;
        }
        if (best == ~0u)
            break;
        picked[n] = best;
        const DxilRow& r = rows[best];
        printf("  %s  isa %6u  dxil %7u / dxc %7u (x%.2f)  pso %8.2f / dxc %8.2f ms (x%.2f)\n", r.key,
               r.isa_bytes, r.dxil_bytes, r.dxc_bytes, r.dxc_bytes ? (f64)r.dxil_bytes / r.dxc_bytes : 0.0,
               r.pso_ms, r.pso_dxc_ms, r.pso_dxc_ms > 0 ? r.pso_ms / r.pso_dxc_ms : 0.0);
    }
}

// --- dxil-all ----------------------------------------------------------------------------------------

// Which containers --pso creates pipelines from.
enum : u8 {
    PSO_OURS = 1,
    PSO_DXC = 2,
};

struct DxilAllOptions {
    const char* out_dir;
    u32 stages; // by ShaderStage bit
    u32 pairs;  // graphics pipelines --pso samples
    bool dxc;
    bool predicate;
    u8 pso; // PSO_* bits
    u32 runs;
    bool verbose;
};

static ProgramList g_programs;

// --- graphics pipelines ------------------------------------------------------------------------------

// A vertex or pixel program both paths built, kept for --pso's pipelines.
struct GraphicsProgram {
    u32 row;
    ShaderInfo info;
    TranslatedShader t; // what the pipeline needs (its HLSL released)
    DxilBytes ours;
    IDxcBlob* dxc;
};

static GraphicsProgram* g_graphics;
static u32 g_graphics_count;

static void keep_graphics(u32 row, const ShaderInfo& info, const TranslatedShader& t, const DxilBytes& ours,
                          IDxcBlob* dxc) {
    if (!g_graphics)
        g_graphics =
            (GraphicsProgram*)calloc(g_programs.count ? g_programs.count : 1, sizeof(GraphicsProgram));
    if (!g_graphics || g_graphics_count == g_programs.count)
        return;
    GraphicsProgram& g = g_graphics[g_graphics_count++];
    g.row = row;
    g.info = info;
    g.t = t;
    g.t.hlsl = {};
    g.ours.append(ours.data, ours.size);
    g.dxc = dxc;
    dxc->AddRef();
}

// The export parameter each attribute a pixel shader reads comes from (ShaderInfo::ps_input_param).
static u32 pixel_params_read(const GraphicsProgram& ps) {
    u32 params = 0;
    for (u32 i = 0; i < 32; i++)
        if (ps.t.ps_attribute_mask & (1u << i))
            params |= 1u << (ps.info.ps_input_param[i] ? ps.info.ps_input_param[i] - 1u : i);
    return params;
}

// A render target format for SPI_SHADER_COL_FORMAT export format `f` (the emulator takes the bound
// targets' formats; these are formats of the kind each export writes).
static DXGI_FORMAT target_format(u32 f) {
    switch (f) {
    case 1:
        return DXGI_FORMAT_R32_FLOAT;
    case 2:
    case 3:
        return DXGI_FORMAT_R32G32_FLOAT;
    case 4:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case 5:
        return DXGI_FORMAT_R16G16B16A16_UNORM;
    case 6:
        return DXGI_FORMAT_R16G16B16A16_SNORM;
    case 9:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    default: // 7 and 8 are integer formats; a float target stands in for them and for none
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    }
}

// The root signature the emulator gives a graphics pipeline of these programs (program_root_signature for
// both stages: their root parameters are the same, each stage's inline samplers visible to it alone).
static ID3D12RootSignature* pipeline_root_signature(ID3D12Device* device, const GraphicsProgram& vs,
                                                    const GraphicsProgram& ps) {
    D3D12_ROOT_PARAMETER1 params[4 + SHADER_MAX_ROOT_PARAMETERS] = {};
    u32 count = 0;
    u32 user_sgprs = vs.info.user_sgprs > ps.info.user_sgprs ? vs.info.user_sgprs : ps.info.user_sgprs;
    if (user_sgprs) {
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants.Num32BitValues = (user_sgprs + 3u) & ~3u;
        p.Constants.RegisterSpace = 100;
    }
    for (u32 i = 0; i < ps.info.parameter_count && i < SHADER_MAX_ROOT_PARAMETERS; i++) {
        const UserDataParameter& u = ps.info.parameters[i];
        if (u.kind != USER_DATA_ROOT_CBV && u.kind != USER_DATA_ROOT_SRV && u.kind != USER_DATA_ROOT_UAV)
            continue;
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType =
            u.kind == USER_DATA_ROOT_UAV ? D3D12_ROOT_PARAMETER_TYPE_UAV : D3D12_ROOT_PARAMETER_TYPE_SRV;
        p.Descriptor.ShaderRegister = u.root_register;
        p.Descriptor.RegisterSpace = 100;
        p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    }
    D3D12_ROOT_PARAMETER1& shadow = params[count++];
    shadow.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    shadow.Descriptor.RegisterSpace = SHADER_DESCRIPTOR_SHADOW_SPACE;
    shadow.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    D3D12_STATIC_SAMPLER_DESC1 samplers[2 * SHADER_MAX_INLINE_SAMPLERS] = {};
    u32 sampler_count = 0;
    const GraphicsProgram* stages[2] = {&vs, &ps};
    for (u32 s = 0; s < 2; s++) {
        const TranslatedShader& t = stages[s]->t;
        for (u32 k = 0; k < t.sampler_count && k < SHADER_MAX_INLINE_SAMPLERS; k++) {
            const InlineSampler& in = t.samplers[k];
            D3D12_STATIC_SAMPLER_DESC1& d = samplers[sampler_count++];
            d.Filter = (D3D12_FILTER)in.filter;
            d.AddressU = (D3D12_TEXTURE_ADDRESS_MODE)in.address[0];
            d.AddressV = (D3D12_TEXTURE_ADDRESS_MODE)in.address[1];
            d.AddressW = (D3D12_TEXTURE_ADDRESS_MODE)in.address[2];
            d.MipLODBias = in.mip_bias;
            d.MaxAnisotropy = in.max_anisotropy;
            d.ComparisonFunc = (D3D12_COMPARISON_FUNC)in.comparison;
            d.BorderColor = (D3D12_STATIC_BORDER_COLOR)in.border_color;
            d.MinLOD = in.min_lod;
            d.MaxLOD = in.max_lod;
            d.ShaderRegister = k;
            d.RegisterSpace = SHADER_INLINE_SAMPLER_SPACE;
            d.ShaderVisibility = s ? D3D12_SHADER_VISIBILITY_PIXEL : D3D12_SHADER_VISIBILITY_VERTEX;
            d.Flags =
                in.unnormalized ? D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES : D3D12_SAMPLER_FLAG_NONE;
        }
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned = {};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
    versioned.Desc_1_2.NumParameters = count;
    versioned.Desc_1_2.pParameters = params;
    versioned.Desc_1_2.NumStaticSamplers = sampler_count;
    versioned.Desc_1_2.pStaticSamplers = samplers;
    versioned.Desc_1_2.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
                               D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                               D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    ID3DBlob* blob = nullptr;
    ID3DBlob* error = nullptr;
    if (FAILED(D3D12SerializeVersionedRootSignature(&versioned, &blob, &error))) {
        fprintf(stderr, "root signature: %s\n", error ? (const char*)error->GetBufferPointer() : "?");
        release_com(error);
        return nullptr;
    }
    ID3D12RootSignature* rs = nullptr;
    device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rs));
    release_com(blob);
    return rs;
}

// Creates the graphics pipeline of `vs` and `ps` (ours or DXC's each): the milliseconds it took, -1 if the
// runtime refused it.
static f64 create_graphics_pipeline(ID3D12Device* device, ID3D12RootSignature* rs, const GraphicsProgram& vs,
                                    bool ours_vs, const GraphicsProgram& ps, bool ours_ps) {
    D3D12_INPUT_ELEMENT_DESC elements[SHADER_MAX_VERTEX_ELEMENTS];
    u32 element_count = 0;
    for (u32 i = 0; i < vs.info.element_count && i < SHADER_MAX_VERTEX_ELEMENTS; i++)
        if (vs.t.vertex_element_mask & (1u << i))
            elements[element_count++] = {"E",
                                         i,
                                         (DXGI_FORMAT)vs.t.element_format[i],
                                         vs.info.elements[i].slot,
                                         vs.info.elements[i].offset,
                                         D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                                         0};
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.VS = ours_vs ? D3D12_SHADER_BYTECODE{vs.ours.data, vs.ours.size}
                   : D3D12_SHADER_BYTECODE{vs.dxc->GetBufferPointer(), vs.dxc->GetBufferSize()};
    d.PS = ours_ps ? D3D12_SHADER_BYTECODE{ps.ours.data, ps.ours.size}
                   : D3D12_SHADER_BYTECODE{ps.dxc->GetBufferPointer(), ps.dxc->GetBufferSize()};
    d.SampleMask = 0xFFFFFFFFu;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.InputLayout = {elements, element_count};
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    for (u32 i = 0; i < 8; i++) {
        if (!(ps.t.ps_target_mask & (1u << i)))
            continue;
        d.NumRenderTargets = i + 1;
        d.RTVFormats[i] = target_format((ps.info.ps_color_format >> (4 * i)) & 0xF);
        d.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    for (u32 i = 0; i < d.NumRenderTargets; i++)
        if (d.RTVFormats[i] == DXGI_FORMAT_UNKNOWN)
            d.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
    if (ps.t.ps_writes_depth) {
        d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    }
    d.SampleDesc.Count = 1;
    ID3D12PipelineState* pso = nullptr;
    f64 t0 = milliseconds_now();
    HRESULT hr = device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso));
    f64 elapsed = milliseconds_now() - t0;
    release_com(pso);
    if (FAILED(hr))
        fprintf(stderr, "pipeline creation failed (0x%08lx)\n", (unsigned long)hr);
    return SUCCEEDED(hr) ? elapsed : -1.0;
}

// --pso for graphics: pairs, the sample, four pipelines per pair.
static void graphics_pipelines(ID3D12Device* device, const DxilRow* rows, u32 limit, bool verbose) {
    // Pixel shaders by size (a stratified sample takes them evenly across the sizes).
    u32 pixel_count = 0;
    u32* pixels = (u32*)malloc(sizeof(u32) * (g_graphics_count ? g_graphics_count : 1));
    for (u32 i = 0; pixels && i < g_graphics_count; i++)
        if (g_graphics[i].info.stage == SHADER_PIXEL)
            pixels[pixel_count++] = i;
    for (u32 i = 1; i < pixel_count; i++) { // insertion sort by ISA size
        u32 v = pixels[i], j = i;
        while (j > 0 && rows[g_graphics[pixels[j - 1]].row].isa_bytes > rows[g_graphics[v].row].isa_bytes) {
            pixels[j] = pixels[j - 1];
            j--;
        }
        pixels[j] = v;
    }
    // A vertex shader for each pixel shader: the same root layout, exporting exactly what it reads.
    u32* partner = (u32*)malloc(sizeof(u32) * (pixel_count ? pixel_count : 1));
    u32 paired = 0;
    for (u32 k = 0; partner && k < pixel_count; k++) {
        const GraphicsProgram& ps = g_graphics[pixels[k]];
        u32 reads = pixel_params_read(ps);
        partner[k] = ~0u;
        for (u32 i = 0; i < g_graphics_count && partner[k] == ~0u; i++) {
            const GraphicsProgram& vs = g_graphics[i];
            if (vs.info.stage != SHADER_VERTEX || vs.t.vs_param_mask != reads ||
                vs.info.parameter_count != ps.info.parameter_count ||
                memcmp(vs.info.parameters, ps.info.parameters,
                       sizeof(UserDataParameter) * ps.info.parameter_count))
                continue;
            partner[k] = i;
        }
        paired += partner[k] != ~0u;
    }
    u32 sampled = 0, both = 0, dxc_refused = 0, ours_refused = 0, mixed_refused = 0;
    f64* ours_ms = (f64*)malloc(sizeof(f64) * (limit ? limit : 1));
    f64* dxc_ms = (f64*)malloc(sizeof(f64) * (limit ? limit : 1));
    f64* ratio = (f64*)malloc(sizeof(f64) * (limit ? limit : 1));
    u32 step_den = paired > limit ? limit : paired;
    for (u32 s = 0; partner && ours_ms && dxc_ms && ratio && s < step_den; s++) {
        // The s-th of step_den evenly spaced picks among the paired pixel shaders (by size).
        u32 want = (u32)((u64)s * paired / step_den), seen = 0, k = 0;
        for (; k < pixel_count; k++)
            if (partner[k] != ~0u && seen++ == want)
                break;
        if (k == pixel_count)
            break;
        const GraphicsProgram& ps = g_graphics[pixels[k]];
        const GraphicsProgram& vs = g_graphics[partner[k]];
        ID3D12RootSignature* rs = pipeline_root_signature(device, vs, ps);
        if (!rs)
            continue;
        sampled++;
        // Our pair and DXC's, alternating which goes first; then the mixed pairs.
        f64 ours = 0, dxc = 0;
        for (u32 j = 0; j < 2; j++) {
            if ((j ^ (s & 1)) == 0)
                ours = create_graphics_pipeline(device, rs, vs, true, ps, true);
            else
                dxc = create_graphics_pipeline(device, rs, vs, false, ps, false);
        }
        f64 mixed_a = create_graphics_pipeline(device, rs, vs, true, ps, false);
        f64 mixed_b = create_graphics_pipeline(device, rs, vs, false, ps, true);
        release_com(rs);
        if (dxc < 0) {
            dxc_refused++;
            if (verbose)
                printf("  pair %s + %s: the runtime refuses DXC's pipeline\n", rows[vs.row].key,
                       rows[ps.row].key);
            continue;
        }
        if (ours < 0 || mixed_a < 0 || mixed_b < 0) {
            ours_refused += ours < 0;
            mixed_refused += (mixed_a < 0) + (mixed_b < 0);
            printf("  pair %s + %s: the runtime refuses %s\n", rows[vs.row].key, rows[ps.row].key,
                   ours < 0      ? "our pipeline"
                   : mixed_a < 0 ? "our VS with DXC's PS"
                                 : "DXC's VS with our PS");
            continue;
        }
        ours_ms[both] = ours;
        dxc_ms[both] = dxc;
        ratio[both] = ours / dxc;
        both++;
    }
    printf(
        "\ngraphics pipelines: %u pixel shaders, %u paired with a vertex shader; %u sampled: %u created on "
        "all four pairings, DXC's refused %u, ours refused %u, mixed refused %u\n",
        pixel_count, paired, sampled, both, dxc_refused, ours_refused, mixed_refused);
    f64* columns[3] = {ours_ms, dxc_ms, ratio};
    static const char* const k_names[3] = {"ours (VS + PS)", "DXC (VS + PS)", "ours / DXC"};
    for (u32 c = 0; c < 3 && both; c++) {
        f64 sum = 0;
        for (u32 i = 0; i < both; i++)
            sum += columns[c][i];
        qsort(columns[c], both, sizeof(f64), compare_f64);
        printf("  %-30s %5u  total %11.1f  median %9.3f  p10 %9.3f  p90 %9.3f  max %9.2f\n", k_names[c], both,
               sum, sorted_percentile(columns[c], both, 0.5), sorted_percentile(columns[c], both, 0.1),
               sorted_percentile(columns[c], both, 0.9), columns[c][both - 1]);
    }
    free(ours_ms);
    free(dxc_ms);
    free(ratio);
    free(partner);
    free(pixels);
}

static int dxil_all(const char* sources, const DxilAllOptions& o, const ShaderTarget& target) {
    full_speed();
    char source[MAX_PATH];
    for (const char* s = sources; *s;) {
        usize l = 0;
        while (s[l] && s[l] != ';')
            l++;
        snprintf(source, sizeof(source), "%.*s", (int)l, s);
        add_source(&g_programs, source);
        s += l + (s[l] == ';');
    }
    DxcCreateInstanceProc create_validator = dxc_entry(L"dxil.dll");
    IDxcValidator* validator = nullptr;
    if (!create_validator || FAILED(create_validator(CLSID_DxcValidator, IID_PPV_ARGS(&validator)))) {
        fprintf(stderr, "dxil.dll is missing (copy it next to shader_tool.exe)\n");
        return 1;
    }
    IDxcCompiler3* compiler = nullptr;
    if (o.dxc || o.pso) { // the driver warm-up compiles with DXC too
        DxcCreateInstanceProc create_compiler = dxc_entry(L"dxcompiler.dll");
        if (!create_compiler || FAILED(create_compiler(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)))) {
            fprintf(stderr, "dxcompiler.dll is missing (copy it next to shader_tool.exe)\n");
            return 1;
        }
    }
    ID3D12Device* device = nullptr;
    if (o.pso && !(device = create_device())) {
        fprintf(stderr, "no D3D12 device\n");
        return 1;
    }
    IDxcBlob* empty_program = device && compiler ? warm_up_driver(device, compiler) : nullptr;
    // The container hash the emulator writes for this device: the runtime skips checking a bypass hash.
    DxilHashMode hash = DXIL_HASH_RETAIL;
    D3D12_FEATURE_DATA_BYTECODE_BYPASS_HASH_SUPPORTED bypass = {};
    if (device &&
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_BYTECODE_BYPASS_HASH_SUPPORTED, &bypass,
                                              sizeof(bypass))) &&
        bypass.Supported)
        hash = DXIL_HASH_BYPASS;
    FILE* csv = nullptr;
    if (o.out_dir) {
        // The directory and any missing parents.
        char path[MAX_PATH];
        snprintf(path, sizeof(path), "%s", o.out_dir);
        for (char* c = path + 1; *c; c++)
            if ((*c == '\\' || *c == '/') && c[-1] != ':') {
                char separator = *c;
                *c = 0;
                CreateDirectoryA(path, nullptr);
                *c = separator;
            }
        CreateDirectoryA(path, nullptr);
        snprintf(path, sizeof(path), "%s\\dxil_all.csv", o.out_dir);
        csv = fopen(path, "w");
        if (csv)
            fprintf(csv,
                    "key,stage,isa_bytes,translated,lowered,valid,front_ms,lower_ms,dxil_bytes,instructions,"
                    "blocks,hlsl_ms,dxc_ms,dxc_bytes,pso_ms,pso_dxc_ms,error\n");
    }

    DxilRow* rows = (DxilRow*)calloc(g_programs.count ? g_programs.count : 1, sizeof(DxilRow));
    f64* scratch = (f64*)malloc(sizeof(f64) * (g_programs.count ? g_programs.count : 1));
    static MessageTable failures, invalid, refused;
    IrModule* ir = ir_create();
    DxilLowering* lowering = dxil_lowering_create();
    TranslatedShader out = {};
    TranslatedShader hlsl = {};
    IrShaderDesc desc;
    DxilBytes code;
    u32 count = 0;
    for (u32 p = 0; p < g_programs.count; p++) {
        const char* path = g_programs.paths[p];
        ShaderInfo info;
        u8* bin = nullptr;
        u32 size = 0;
        if (!load_program(path, &info, &bin, &size))
            continue;
        if (!((o.stages >> info.stage) & 1)) {
            free(bin);
            continue;
        }
        bool mesh = info.stage == SHADER_MESH;
        DxilRow& r = rows[count++];
        r.stage = (u8)info.stage;
        const char* key = path;
        for (const char* c = path; *c; c++)
            if (*c == '\\' || *c == '/')
                key = c + 1;
        snprintf(r.key, sizeof(r.key), "%s", key);
        r.isa_bytes = size;
        char error[256] = {};

        // Translation and lowering, each the best of `runs`.
        r.front_ms = r.lower_ms = 1e30;
        for (u32 run = 0; run < o.runs; run++) {
            f64 t0 = milliseconds_now();
            IrTranslateOptions options = {};
            options.predicate = o.predicate;
            r.translated = shader_translate_ir(bin, size, info, target, ir, &desc, &out, &options);
            f64 t1 = milliseconds_now();
            if (!run && o.predicate && o.verbose && r.translated)
                printf("%s: %s\n", key, desc.predicate_backend ? "predicate" : "compatibility");
            if (t1 - t0 < r.front_ms)
                r.front_ms = t1 - t0;
            if (!r.translated)
                break;
            desc.desc.resources = desc.resources;
            desc.desc.outputs.elements = desc.outputs;
            code.size = 0;
            r.lowered = dxil_from_ir(lowering, ir, desc.desc, hash, &code, error, sizeof(error));
            f64 t2 = milliseconds_now();
            if (t2 - t1 < r.lower_ms)
                r.lower_ms = t2 - t1;
            if (!r.lowered)
                break;
        }
        // The emulator warns about these (the pipeline's register doesn't match the program).
        if (r.translated && out.dropped_position_exports && o.verbose)
            printf("%s: position exports 0x%x dropped: PA_CL_VS_OUT_CNTL 0x%08x places nothing on them\n",
                   r.key, out.dropped_position_exports, info.vs_out_cntl);
        if (!r.translated) {
            snprintf(error, sizeof(error), "%s", out.error);
            r.front_ms = r.lower_ms = 0;
            // With --dxc, whether the HLSL front end takes the program (the IR front end refuses more only
            // where it hasn't ported something yet).
            bool hlsl_takes = o.dxc && shader_translate(bin, size, info, target, &hlsl);
            count_message(&failures,
                          !o.dxc       ? "translation fails (see ir-all)"
                          : hlsl_takes ? "translation fails, the HLSL front end's succeeds"
                                       : "translation fails, as the HLSL front end's does",
                          r.key);
            if (o.verbose)
                printf("%s: IR front end: %s\n", r.key, error);
        } else if (!r.lowered) {
            r.lower_ms = 0;
            count_message(&failures, error, r.key);
            if (o.verbose)
                printf("%s: lowering: %s\n", r.key, error);
        } else {
            DxilLoweringStats stats = dxil_lowering_stats(lowering);
            r.dxil_bytes = code.size;
            r.instructions = stats.instructions;
            r.blocks = stats.blocks;
            char* messages = nullptr;
            r.valid = validate_dxil(validator, code, &messages);
            if (!r.valid) {
                count_validator_errors(&invalid, messages, r.key);
                if (o.verbose)
                    printf("%s: validation:\n%s\n", r.key, messages ? messages : "");
                snprintf(error, sizeof(error), "invalid");
            }
            if (o.out_dir) {
                char name[MAX_PATH + 32];
                snprintf(name, sizeof(name), "%s\\%s.dxil", o.out_dir, r.key);
                write_whole_file(name, code.data, code.size);
                if (messages) {
                    snprintf(name, sizeof(name), "%s\\%s.txt", o.out_dir, r.key);
                    write_whole_file(name, messages, strlen(messages));
                }
            }
            free(messages);
        }

        // The fallback path: report front end and DXC separately.
        IDxcBlob* object = nullptr;
        if (o.dxc && compiler && r.lowered) { // also for invalid ones (compared only where valid)
            f64 t0 = milliseconds_now();
            char dxc_error[160] = {};
            bool hlsl_ok = shader_translate(bin, size, info, target, &hlsl);
            f64 t1 = milliseconds_now();
            r.hlsl_ms = t1 - t0;
            if (hlsl_ok && dxc_compile(compiler, hlsl.hlsl, &object, dxc_error, sizeof(dxc_error), info.stage)) {
                r.dxc_ms = milliseconds_now() - t1;
                r.dxc_bytes = (u32)object->GetBufferSize();
                if (info.stage != SHADER_COMPUTE) {
                    bool verbose = o.verbose && r.valid;
                    if (verbose)
                        printf("%s:\n", r.key);
                    u32 in = compare_part(code, object, "ISG1", verbose);
                    u32 out = compare_part(code, object, "OSG1", verbose);
                    u32 worst = in > out ? in : out;
                    r.signatures = worst == 0   ? SIGNATURES_EQUAL
                                   : worst == 1 ? SIGNATURES_USAGE
                                                : SIGNATURES_DIFFER;
                    // A pixel shader of either path must link with our mesh program: no difference at all.
                    if (mesh && out != 0)
                        count_message(&failures, "mesh output signature differs from DXC's", r.key);
                }
                if (o.out_dir) {
                    char name[MAX_PATH + 32];
                    snprintf(name, sizeof(name), "%s\\%s.dxc.dxil", o.out_dir, r.key);
                    write_whole_file(name, object->GetBufferPointer(), object->GetBufferSize());
                }
            } else {
                count_message(&failures, dxc_error[0] ? dxc_error : "HLSL translation fails", r.key);
            }
        }

        if (object && r.valid && o.pso && (info.stage == SHADER_VERTEX || info.stage == SHADER_PIXEL))
            keep_graphics(count - 1, info, out, code, object);

        // The driver: ours first on even rows, DXC's first on odd ones, so neither always runs second.
        // Mesh programs pair with a pixel shader reading all their outputs (compiled once per signature).
        IDxcBlob* ps = nullptr;
        if (device && r.valid && mesh && compiler) {
            Text source = {};
            mesh_pixel_shader_hlsl(desc.desc.outputs, &source);
            char ps_error[160];
            if (!dxc_compile(compiler, source, &ps, ps_error, sizeof(ps_error), SHADER_PIXEL))
                count_message(&failures, ps_error, r.key);
            source.release();
        }
        if (device && r.valid && (info.stage == SHADER_COMPUTE || (mesh && ps))) {
            ID3D12RootSignature* rs = program_root_signature(device, info, out);
            if (rs) {
                if (empty_program && !mesh)
                    create_compute_pipeline(device, rs, empty_program->GetBufferPointer(),
                                            empty_program->GetBufferSize());
                for (u32 k = 0; k < 2; k++) {
                    bool ours = (k ^ (count & 1)) == 0;
                    const void* c = ours     ? (const void*)code.data
                                    : object ? object->GetBufferPointer()
                                             : nullptr;
                    usize c_size = ours ? code.size : object ? object->GetBufferSize() : 0;
                    if (!c || !(o.pso & (ours ? PSO_OURS : PSO_DXC)))
                        continue;
                    f64 ms = mesh ? create_mesh_pipeline(device, rs, c, c_size, ps->GetBufferPointer(),
                                                         ps->GetBufferSize())
                                  : create_compute_pipeline(device, rs, c, c_size);
                    (ours ? r.pso_ms : r.pso_dxc_ms) = ms;
                }
                if (r.pso_ms < 0)
                    count_message(&refused, "our pipeline refused", r.key);
                if (r.pso_dxc_ms < 0)
                    count_message(&refused, "DXC's pipeline refused", r.key);
            }
            release_com(rs);
        }
        release_com(ps);
        release_com(object);
        if (csv) {
            for (char* c = error; *c; c++)
                if (*c == ',' || *c == '\n' || *c == '\r')
                    *c = ';';
            fprintf(csv, "%s,%s,%u,%d,%d,%d,%.4f,%.4f,%u,%u,%u,%.4f,%.3f,%u,%.3f,%.3f,%s\n", r.key,
                    k_stage_names[info.stage & 3], r.isa_bytes, r.translated, r.lowered, r.valid, r.front_ms,
                    r.lower_ms, r.dxil_bytes, r.instructions, r.blocks, r.hlsl_ms, r.dxc_ms, r.dxc_bytes,
                    r.pso_ms, r.pso_dxc_ms, error);
            fflush(csv);
        }
        free(bin);
    }
    if (csv)
        fclose(csv);

    u32 translated = 0, lowered = 0, valid = 0, stages[4] = {};
    for (u32 i = 0; i < count; i++) {
        translated += rows[i].translated;
        lowered += rows[i].lowered;
        valid += rows[i].valid;
        stages[rows[i].stage & 3]++;
    }
    printf("%u programs (%u compute, %u vertex, %u pixel, %u mesh): %u translate, %u lower, %u validate "
           "(container hash: %s)\n",
           count, stages[SHADER_COMPUTE], stages[SHADER_VERTEX], stages[SHADER_PIXEL], stages[SHADER_MESH],
           translated, lowered, valid, hash == DXIL_HASH_BYPASS ? "bypass" : "retail");
    u32 signatures[4] = {};
    for (u32 i = 0; i < count; i++)
        if (rows[i].valid)
            signatures[rows[i].signatures]++;
    if (signatures[SIGNATURES_EQUAL] + signatures[SIGNATURES_USAGE] + signatures[SIGNATURES_DIFFER])
        printf(
            "signatures (ISG1, OSG1) against DXC's: %u equal, %u equal but for usage masks, %u different\n",
            signatures[SIGNATURES_EQUAL], signatures[SIGNATURES_USAGE], signatures[SIGNATURES_DIFFER]);
    if (failures.used) {
        printf("\nnot lowered or not compared:\n");
        print_messages(&failures);
    }
    if (invalid.used) {
        printf("\nvalidator errors (programs with each):\n");
        print_messages(&invalid);
    }
    if (refused.used) {
        printf("\nruntime refusals:\n");
        print_messages(&refused);
    }
    printf("\nper program (ms, KB):\n");
    print_column("translate (front end + opt)", rows, count, scratch, col_front, row_lowered);
    print_column("lower", rows, count, scratch, col_lower, row_lowered);
    print_column("translate + lower", rows, count, scratch, col_translate, row_lowered);
    print_column("DXIL KB", rows, count, scratch, col_dxil_kb, row_lowered);
    print_column("DXIL instructions", rows, count, scratch, col_instructions, row_lowered);
    if (o.dxc) {
        printf("compared with HLSL + DXC -O3 (programs both build):\n");
        print_column("ours: translate + lower", rows, count, scratch, col_translate, row_compared);
        print_column("fallback: HLSL translation", rows, count, scratch, col_hlsl_ms, row_compared);
        print_column("fallback: DXC compile", rows, count, scratch, col_dxc_ms, row_compared);
        print_column("ours: DXIL KB", rows, count, scratch, col_dxil_kb, row_compared);
        print_column("DXC: DXIL KB", rows, count, scratch, col_dxc_kb, row_compared);
        print_column("size ours / DXC", rows, count, scratch, col_size_ratio, row_compared);
    }
    if (o.pso) {
        printf("driver pipeline creation:\n");
        print_column("ours", rows, count, scratch, col_pso, row_pso);
        if (o.dxc && (o.pso & PSO_DXC)) {
            print_column("DXC", rows, count, scratch, col_pso_dxc, row_pso_dxc);
            printf("  programs with both:\n");
            print_column("ours", rows, count, scratch, col_pso, row_pso_both);
            print_column("DXC", rows, count, scratch, col_pso_dxc, row_pso_both);
            print_column("ours / DXC", rows, count, scratch, col_pso_ratio, row_pso_both);
        }
    }
    if (o.dxc) {
        print_worst("largest DXIL relative to DXC", rows, count, col_size_ratio, row_compared, 12);
        print_worst("most DXIL bytes over DXC", rows, count, col_size_excess, row_compared, 12);
    }
    if (o.pso == (PSO_OURS | PSO_DXC) && o.dxc) {
        print_worst("slowest pipelines relative to DXC's", rows, count, col_pso_ratio, row_pso_both, 12);
        print_worst("most driver time over DXC's", rows, count, col_pso_excess, row_pso_both, 12);
    }
    if (device && g_graphics_count)
        graphics_pipelines(device, rows, o.pairs, o.verbose);
    for (u32 i = 0; i < g_graphics_count; i++) {
        g_graphics[i].ours.release();
        release_com(g_graphics[i].dxc);
    }
    free(g_graphics);

    out.hlsl.release();
    hlsl.hlsl.release();
    code.release();
    dxil_lowering_destroy(lowering);
    ir_destroy(ir);
    free(rows);
    free(scratch);
    release_com(empty_program);
    release_com(device);
    release_com(compiler);
    release_com(validator);
    return valid == lowered && failures.used == 0 ? 0 : 1;
}

int dxil_all_command(int argc, char** argv, const ShaderTarget& target) {
    DxilAllOptions o = {};
    o.runs = 1;
    o.stages = 1u << SHADER_COMPUTE | 1u << SHADER_VERTEX | 1u << SHADER_PIXEL | 1u << SHADER_MESH;
    o.pairs = 200;
    const char* sources = argc >= 3 ? argv[2] : nullptr;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--predicate"))
            o.predicate = true;
        else if (!strcmp(argv[i], "--dxc"))
            o.dxc = true;
        else if (!strcmp(argv[i], "--pso"))
            o.pso = PSO_OURS | PSO_DXC;
        else if (!strcmp(argv[i], "--pso-ours"))
            o.pso = PSO_OURS;
        else if (!strcmp(argv[i], "--pso-dxc")) {
            o.pso = PSO_DXC;
            o.dxc = true; // needs DXC's containers
        } else if (!strcmp(argv[i], "--stages") && i + 1 < argc) {
            o.stages = 0;
            for (const char* c = argv[++i]; *c; c++)
                o.stages |= *c == 'c'   ? 1u << SHADER_COMPUTE
                            : *c == 'v' ? 1u << SHADER_VERTEX
                            : *c == 'p' ? 1u << SHADER_PIXEL
                            : *c == 'm' ? 1u << SHADER_MESH
                                        : 0u;
        } else if (!strcmp(argv[i], "--pairs") && i + 1 < argc)
            o.pairs = (u32)atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc)
            o.runs = (u32)atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v"))
            o.verbose = true;
        else if (argv[i][0] != '-' && !o.out_dir)
            o.out_dir = argv[i];
        else
            sources = nullptr;
    }
    if (!sources || !o.runs) {
        fprintf(stderr,
                "usage: shader_tool dxil-all <dir|@list>[;...] [out dir] [--predicate] [--stages cvpm] [--dxc] [--pso | "
                "--pso-ours | --pso-dxc] [-r <runs>] [-v]\n");
        return 1;
    }
    return dxil_all(sources, o, target);
}
