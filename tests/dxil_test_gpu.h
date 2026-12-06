// Shared by the DXIL tests (writer, lowering): dxil.dll validation and a small D3D12 harness that runs
// compute shaders over one output buffer and creates graphics and mesh pipelines.

#pragma once

#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "common/types.h"
#include "shader/dxil/dxil_buffer.h"

// Threads per compute group and dwords in the output buffer.
#define THREADS 64
// What the root SRV buffer (t0 space101 in BIND_SAMPLE) holds per dword.
#define INFO_VALUE(i) (1000 + (i) * 7)

// The DxcCreateInstance of a DXC DLL (dxil.dll, dxcompiler.dll), or null if it is missing.
DxcCreateInstanceProc dxc_entry(const wchar_t* dll);
// Validates a container with dxil.dll; with `sign`, in place (dxil.dll then writes its digest). True
// if valid; prints the validator's messages otherwise.
bool dxil_validate(IDxcValidator* validator, const char* what, DxilBytes& container, bool sign = false);
// A signature part ("ISG1", "OSG1", "PSG1") of a container as text, a line per row: name, semantic index,
// system value, component type, register, mask and the never-writes (outputs) or always-reads (inputs)
// mask, what desktop linkage compares. Empty if the container has no such part.
void signature_text(const void* container, usize size, const char* part, char* out, usize out_size);
// SLUDGE_DXIL_TEST_DUMP=<dir> writes the container there as <name>.dxil (for dxc -dumpbin / dxv).
void dxil_dump(const char* name, const DxilBytes& code);

struct Gpu {
    ID3D12Device* device;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList* list;
    ID3D12Fence* fence;
    u64 fence_value;
    ID3D12Resource* output; // UAV, THREADS dwords
    ID3D12Resource* readback;
    ID3D12Resource* info;       // upload buffer read through a root SRV: INFO_VALUE(i)
    ID3D12DescriptorHeap* heap; // slot 0: raw UAV of `output`, slot 1: null Texture2D
    bool bypass;                // the runtime accepts the BYPASS digest
    bool wave32;                // compute can run waves of 32 lanes ([WaveSize(32)])
    u8 wave_min, wave_max;      // D3D12_FEATURE_DATA_D3D12_OPTIONS1 WaveLaneCountMin/Max
    bool mesh;                  // mesh shaders are supported
    bool native16;              // native 16-bit shader operations are supported
    bool doubles;               // double precision shader operations are supported
};

// False with a reason for machines without a shader model 6.6 device.
bool gpu_init(Gpu& g, const char** why);
void gpu_release(Gpu& g);

// How a compute test binds its resources.
enum Binding {
    BIND_ROOT_UAV,               // u0: root UAV of the output
    BIND_HEAP,                   // directly indexed heap (slot 0 = output)
    BIND_ROOT_UAV_AND_CONSTANTS, // u0 + 8 root constants at b0 space100
    BIND_SAMPLE,                 // heap + u0 + root SRV t0 space101 + static point sampler s0 space102
};

// Creates the pipeline (false if the runtime refuses it), runs one group and reads the output back.
bool run_compute(Gpu& g, const char* what, const DxilBytes& code, Binding binding, const u32* constants,
                 u32* out);
// With `depth`, the pipeline has a D32 depth target (for pixel shaders that write SV_Depth).
bool make_graphics_pipeline(Gpu& g, const DxilBytes& vs, const DxilBytes& ps, bool depth = false);
// A mesh + pixel pipeline through a pipeline state stream (R8G8B8A8 target).
bool make_mesh_pipeline(Gpu& g, const DxilBytes& ms, const DxilBytes& ps);
// Draws one mesh group into a MESH_TARGET_SIZE square R32G32B32A32_FLOAT target cleared to zero and
// reads it back (MESH_TARGET_SIZE^2 * 4 floats, row-major).
#define MESH_TARGET_SIZE 8
bool run_mesh(Gpu& g, const char* what, const DxilBytes& ms, const DxilBytes& ps, f32* pixels);

// A mesh draw (draw_mesh): `groups` groups along X of a mesh + pixel pipeline, with `user_dwords` (a
// multiple of 4, at most 64; 0 for none) root constants at b0 space100, into a `size` square (at most 64)
// R32G32B32A32_FLOAT target cleared to zero.
struct MeshDraw {
    const void* ms;
    usize ms_size;
    const void* ps;
    usize ps_size;
    const u32* user;
    u32 user_dwords;
    u32 groups;
    u32 size;
};
// Draws `d` and reads the target back (size * size * 4 floats, row-major). False (reported) if the runtime
// refuses the pipeline or the draw fails.
bool draw_mesh(Gpu& g, const char* what, const MeshDraw& d, f32* pixels);
// A draw for the graphics translation tests: triangles from up to two vertex buffers through an input
// layout, with the root signature the emulator gives translated programs (user data as root constants at
// b0 space100, the descriptor shadow at t0 space101 over `info`, directly indexed heaps), into
// R32G32B32A32_FLOAT render targets DRAW_TARGET_SIZE square cleared to DRAW_CLEAR and an optional
// D32_FLOAT depth target (cleared to 1, every fragment passes and writes).
#define DRAW_TARGET_SIZE 8
#define DRAW_MAX_TARGETS 4
#define DRAW_CLEAR       (-7.0f)
struct DrawSetup {
    const D3D12_INPUT_ELEMENT_DESC* elements;
    u32 element_count;
    const void* vertices[2]; // per vertex buffer slot (null: none)
    u32 vertex_bytes[2];
    u32 strides[2];
    u32 vertex_count;
    u32 instance_count;
    const u32* constants; // user data: root constants at b0 space100 (a multiple of 4, at most 16)
    u32 constant_count;
    u32 targets; // render targets, 0..DRAW_MAX_TARGETS
    bool depth;
    D3D12_SHADER_BYTECODE gs; // an optional geometry shader
};
// Creates the pipeline (false, printed, if the runtime refuses it), draws and reads back every target
// (`pixels`: DRAW_TARGET_SIZE^2 * 4 floats per target, row-major, targets one after another) and the depth
// (`depth`: DRAW_TARGET_SIZE^2 floats; may be null without a depth target).
bool run_draw(Gpu& g, const char* what, const DrawSetup& d, D3D12_SHADER_BYTECODE vs,
              D3D12_SHADER_BYTECODE ps, f32* pixels, f32* depth);
