#include "hle/d3d12/deferred_dispatch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "gpu/gpu.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/barriers.h"

DeferredDispatch* deferred_dispatch_capture(ConsoleCommandList* list, const PipelineRequest& request) {
    DeferredDispatch* d = (DeferredDispatch*)malloc(sizeof(DeferredDispatch));
    if (!d)
        return nullptr;
    memset(d, 0, sizeof(*d));
    if (!console_try_add_ref(request.pso)) { // the title released it: dispatches with it have no meaning
        free(d);
        return nullptr;
    }
    d->refs = 1;
    d->pso = request.pso;
    d->variant = request.variant;
    const ListState& s = list->state;
    for (u32 i = 0; i < 2; i++)
        if (s.heaps[i] && console_try_add_ref(s.heaps[i]))
            d->heaps[i] = s.heaps[i];
    // Tables are placed, mirrored and noted for the submission now, as for a dispatch recorded at once.
    list_build_user_data(list, false, &d->user_data);
    d->predication = s.predication;
    d->predication_offset = s.predication_offset;
    d->predication_op = s.predication_op;
    if (d->predication)
        d->predication->AddRef();
    return d;
}

void deferred_dispatch_groups(DeferredDispatch* d, u32 x, u32 y, u32 z) {
    d->groups[0] = x;
    d->groups[1] = y;
    d->groups[2] = z;
}

void deferred_dispatch_indirect(DeferredDispatch* d, ID3D12CommandSignature* signature, u32 max_count,
                                ID3D12Resource* arguments, u64 arguments_offset, ID3D12Resource* count,
                                u64 count_offset) {
    signature->AddRef();
    arguments->AddRef();
    if (count)
        count->AddRef();
    d->signature = signature;
    d->max_count = max_count;
    d->arguments = arguments;
    d->arguments_offset = arguments_offset;
    d->count = count;
    d->count_offset = count_offset;
}

void deferred_dispatch_add_ref(DeferredDispatch* d) {
    InterlockedIncrement(&d->refs);
}

void deferred_dispatch_release(DeferredDispatch* d) {
    if (InterlockedDecrement(&d->refs) != 0)
        return;
    // Desktop objects may be in lists the GPU still runs; console objects retire their own the same way.
    gpu_retire(d->predication);
    gpu_retire(d->signature);
    gpu_retire(d->arguments);
    gpu_retire(d->count);
    for (u32 i = 0; i < 2; i++)
        if (d->heaps[i])
            console_release(d->heaps[i]);
    console_release(d->pso);
    free(d);
}

bool deferred_dispatch_ready(const DeferredDispatch* d) {
    return d->variant->state != VARIANT_BUILDING;
}

void deferred_dispatch_wait(const DeferredDispatch* d) {
    for (;;) {
        u32 state = d->variant->state;
        if (state != VARIANT_BUILDING)
            return;
        WaitOnAddress(&d->variant->state, &state, sizeof(state), INFINITE);
    }
}

bool deferred_dispatch_record(const DeferredDispatch* d, ID3D12GraphicsCommandList8* l) {
    const PipelineVariant* v = d->variant;
    if (v->state != VARIANT_READY) {
        console_pipeline_report_skip(d->pso, false);
        return false;
    }
    // In its own list: no state carries over from the title's lists, and nothing it writes may be read
    // before it is done (it ran between two submissions where it was recorded).
    console_record_full_barrier(l);
    ID3D12DescriptorHeap* heaps[2];
    u32 heap_count = 0;
    for (u32 i = 0; i < 2; i++)
        if (d->heaps[i])
            heaps[heap_count++] = d->heaps[i]->visible;
    if (heap_count)
        l->SetDescriptorHeaps(heap_count, heaps);
    l->SetComputeRootSignature(v->signature);
    l->SetPipelineState(v->desktop);
    if (d->predication)
        l->SetPredication(d->predication, d->predication_offset, d->predication_op);
    list_emit_user_data(l, false, d->user_data);
    if (gpu_options().dred || gpu_options().debug_layer) {
        u64 k0 = d->pso && d->pso->programs[0] ? d->pso->programs[0]->key : 0ull;
        wchar_t buf[128];
        if (d->signature)
            _snwprintf(buf, ARRAY_COUNT(buf), L"DEF EI %016llx (max=%u)", (unsigned long long)k0,
                       d->max_count);
        else
            _snwprintf(buf, ARRAY_COUNT(buf), L"DEF CS %016llx (%ux%ux%u)", (unsigned long long)k0,
                       d->groups[0], d->groups[1], d->groups[2]);
        buf[ARRAY_COUNT(buf) - 1] = 0;
        l->SetMarker(0, buf, (UINT)((wcslen(buf) + 1) * sizeof(wchar_t)));
    }
    if (d->signature)
        l->ExecuteIndirect(d->signature, d->max_count, d->arguments, d->arguments_offset, d->count,
                           d->count_offset);
    else
        l->Dispatch(d->groups[0], d->groups[1], d->groups[2]);
    console_record_full_barrier(l);
    console_pipeline_dispatched(d->pso, v);
    return true;
}
