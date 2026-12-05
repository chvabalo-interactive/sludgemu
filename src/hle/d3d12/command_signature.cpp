// Console ID3D12CommandSignature.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/gpu.h"
#include "gpu/indirect_check.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"

static const GUID* const k_command_signature_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                                       &__uuidof(ID3D12Pageable),
                                                       &__uuidof(ID3D12CommandSignature)};

static void command_signature_destroy(void* object);

static const ConsoleClass k_command_signature_class = {"ID3D12CommandSignature", k_command_signature_iids,
                                                       ARRAY_COUNT(k_command_signature_iids),
                                                       command_signature_destroy};

static void* const* g_command_signature_table = nullptr;

static void command_signature_destroy(void* object) {
    ConsoleCommandSignature* s = (ConsoleCommandSignature*)object;
    gpu_retire(s->desktop); // submitted work may still execute indirectly through it
    free(s->arguments);
    if (s->root_signature)
        console_release(s->root_signature);
}

void console_command_signature_init() {
    gpu_indirect_check_init(gpu_device());
    g_command_signature_table = console_build_table("ID3D12CommandSignature", k_command_signature_entries,
                                                    ARRAY_COUNT(k_command_signature_entries), nullptr, 0);
}

// Console-only argument type: a dispatch whose signature has nothing else (12 bytes, as a dispatch's).
#define CONSOLE_INDIRECT_DISPATCH_SINGLE 105

// The desktop signature for a console signature of one draw or dispatch, whose records desktop reads
// the same way. Other signatures (several arguments, console-only ones) get none: their indirect work
// is skipped. Records are checked first and read from the checked copies (gpu/indirect_check.h), packed
// at their own size; the desktop signature of a bundle's non-indexed draws, which can't be checked, reads
// the title's records at their stride.
static ID3D12CommandSignature* desktop_signature(const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                 IndirectWork* work) {
    *work = INDIRECT_NONE;
    if (desc->NumArgumentDescs != 1)
        return nullptr;
    D3D12_INDIRECT_ARGUMENT_DESC argument = {};
    u32 type = (u32)desc->pArgumentDescs[0].Type;
    u32 stride = desc->ByteStride; // the desktop signature's
    switch (type) {
    case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW:
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        *work = INDIRECT_DRAW;
        stride = gpu_indirect_check_record_bytes(INDIRECT_CHECK_DRAW);
        break;
    case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED:
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        *work = INDIRECT_DRAW_INDEXED;
        stride = gpu_indirect_check_record_bytes(INDIRECT_CHECK_DRAW_INDEXED);
        break;
    case CONSOLE_INDIRECT_DISPATCH_SINGLE: {
        // The console argument carries dispatch flags after its type (where desktop arguments keep their
        // first field). None of them is carried out yet: name each set of flags once.
        u32 flags;
        memcpy(&flags, (const u8*)&desc->pArgumentDescs[0] + sizeof(u32), sizeof(flags));
        static volatile long logged = 0;
        if (flags && !(InterlockedOr(&logged, (long)flags) & (long)flags))
            LOG_W("d3d12", "indirect dispatch signature (stride %u) with dispatch flags 0x%x: not carried out "
                           "(0x20: records count threads, 0x4: groups start at 0, 0x8/0x10: ordered append)",
                  desc->ByteStride, flags);
    }
        [[fallthrough]];
    case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH:
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        *work = INDIRECT_DISPATCH;
        stride = gpu_indirect_check_record_bytes(INDIRECT_CHECK_DISPATCH);
        break;
    case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH:
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        *work = INDIRECT_DISPATCH_MESH;
        stride = gpu_indirect_check_record_bytes(INDIRECT_CHECK_DISPATCH_MESH);
        break;
    default:
        return nullptr;
    }
    // Checked records are read at the title's stride by the check, which needs what a desktop signature
    // of that stride would: dword-aligned records that don't overlap.
    if (desc->ByteStride % 4 || desc->ByteStride < stride)
        return nullptr;
    D3D12_COMMAND_SIGNATURE_DESC d = {};
    d.ByteStride = stride;
    d.NumArgumentDescs = 1;
    d.pArgumentDescs = &argument;
    ID3D12CommandSignature* desktop = nullptr;
    HRESULT hr = gpu_device()->CreateCommandSignature(&d, nullptr, IID_PPV_ARGS(&desktop));
    if (FAILED(hr)) {
        LOG_W("d3d12", "creating a desktop command signature (type %u, stride %u) failed (0x%08lx)", type,
              desc->ByteStride, (unsigned long)hr);
        *work = INDIRECT_NONE;
        return nullptr;
    }
    return desktop;
}

HRESULT console_create_command_signature(ConsoleDevice* device, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                         void* root_signature, REFIID iid, void** out) {
    if (!desc || (desc->NumArgumentDescs && !desc->pArgumentDescs))
        return E_INVALIDARG;
    D3D12_INDIRECT_ARGUMENT_DESC* arguments = nullptr;
    if (desc->NumArgumentDescs) {
        usize bytes = desc->NumArgumentDescs * sizeof(D3D12_INDIRECT_ARGUMENT_DESC);
        arguments = (D3D12_INDIRECT_ARGUMENT_DESC*)malloc(bytes);
        if (!arguments)
            return E_OUTOFMEMORY;
        memcpy(arguments, desc->pArgumentDescs, bytes);
    }
    IndirectWork work;
    ID3D12CommandSignature* desktop = desktop_signature(desc, &work);
    if (!desktop) {
        char types[64] = {};
        usize n = 0;
        for (u32 i = 0; i < desc->NumArgumentDescs && n + 8 < sizeof(types); i++)
            n += (usize)snprintf(types + n, sizeof(types) - n, "%s%d", i ? " " : "", arguments[i].Type);
        LOG_W("d3d12",
              "command signature (stride %u, argument types %s) has no desktop equivalent: its indirect "
              "work is skipped",
              desc->ByteStride, types);
    }

    ConsoleCommandSignature* s = (ConsoleCommandSignature*)console_alloc(
        sizeof(ConsoleCommandSignature), &k_command_signature_class, g_command_signature_table, nullptr);
    s->byte_stride = desc->ByteStride;
    s->argument_count = desc->NumArgumentDescs;
    s->arguments = arguments;
    s->desktop = desktop;
    s->work = work;
    if (root_signature && console_try_add_ref(root_signature))
        s->root_signature = root_signature;
    return console_return(s, iid, out);
}
