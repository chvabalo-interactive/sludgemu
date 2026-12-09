#pragma once

#include <stdio.h>
#include <d3d12.h>

#include "common/types.h"

// Single-frame hardware GPU timestamp profiler (--gpu-timings / --gpu-timings-at=S).
// Arms for one frame (Present N -> Present N+1), records EndQuery(TIMESTAMP) spans on
// DIRECT and COMPUTE command lists with zero ResolveQueryData interference mid-frame,
// resolves them in bulk after all queues drain, and writes a per-queue/category/shader report.

#define GPU_TIMING_INVALID 0u

enum GpuTimingKind : u8 {
    GT_LIST = 0,
    GT_GFX,
    GT_MS,
    GT_CS,
    GT_EI_CHK,
    GT_EI_GFX,
    GT_EI_MS,
    GT_EI_CS,
    GT_FSR,
    GT_TWIN,
    GT_BARRIER,
    GT_KIND_COUNT,
};

extern volatile long g_gpu_timings_armed;

inline bool gpu_timings_armed() {
    return g_gpu_timings_armed != 0;
}

typedef void (*GpuTimingsExtraDumpFn)(FILE* f);
void gpu_timings_set_extra_dump(GpuTimingsExtraDumpFn fn);

void gpu_timings_set_path(const wchar_t* path);
void gpu_timings_schedule(u32 seconds);
bool gpu_timings_enabled();
void gpu_timings_present();

u32 gpu_timings_begin(ID3D12GraphicsCommandList* list, D3D12_COMMAND_LIST_TYPE list_type,
                      GpuTimingKind kind, u64 prog0, u64 prog1, u32 arg0, u32 arg1, u32 arg2);
void gpu_timings_end(ID3D12GraphicsCommandList* list, u32 handle);
