#include "gpu/page_write.h"
#include "gpu/pix_events.h"

#include <string.h>

#include "shaders/page_write_cs.h"

static ID3D12RootSignature* g_signature;
static ID3D12PipelineState* g_pipeline;

bool page_write_init(ID3D12Device* device) {
    if (FAILED(device->CreateRootSignature(0, k_page_write_cs, sizeof(k_page_write_cs),
                                           IID_PPV_ARGS(&g_signature))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = g_signature;
    d.CS = {k_page_write_cs, sizeof(k_page_write_cs)};
    return SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&g_pipeline)));
}

void page_write_stage(u8* staged, const u32* contents, const PageRun* runs, u32 count) {
    u32 bits[PT_PAGE_DWORDS / 32] = {};
    for (u32 r = 0; r < count; r++)
        for (u32 i = runs[r].first; i < runs[r].first + runs[r].count; i++)
            bits[i / 32] |= 1u << (i % 32);
    memcpy(staged, contents, PT_PAGE_SIZE);
    memcpy(staged + PT_PAGE_SIZE, bits, sizeof(bits));
}

void page_write_record(ID3D12GraphicsCommandList* list, u64 page, u64 staged) {
    SLUDGE_PIX_GPU(list, "Coherence/Page write");
    list->SetComputeRootSignature(g_signature);
    list->SetPipelineState(g_pipeline);
    list->SetComputeRootShaderResourceView(0, staged);
    list->SetComputeRootUnorderedAccessView(1, page);
    list->Dispatch(PT_PAGE_DWORDS / 4 / 256, 1, 1);
}
