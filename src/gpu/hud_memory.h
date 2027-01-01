#pragma once

#include "common/types.h"

// What the compact GPU row may claim. On a discrete adapter the local budget sits just under
// dedicated VRAM, so usage/budget is the chip. On UMA there is no chip: the local budget includes
// shared system RAM (19.5 GiB on a 780M whose driver advertises 8 GiB dedicated). The ceiling is
// that advertisement when it is at least 1 GiB and still under the budget. A smaller dedicated
// figure is a carveout, not the pool, so the ceiling stays the budget, but the row is never called
// VRAM. `detail_label` is the figure the compact row did not use, for the memory-details section.
struct HudGpuMemory {
    const char* label;
    u64 ceiling;
    const char* detail_label;
    u64 detail;
};

inline HudGpuMemory hud_gpu_memory(bool uma, u64 local_budget, u64 local_dedicated) {
    HudGpuMemory row = {"VRAM", local_budget, nullptr, 0};
    if (!uma)
        return row;
    row.label = "GPU memory";
    const bool advertised = local_dedicated >= MiB(1024) && local_dedicated < local_budget;
    if (advertised) {
        row.ceiling = local_dedicated;
        row.detail_label = "GPU budget";
        row.detail = local_budget;
        return row;
    }
    row.ceiling = local_budget;
    if (local_dedicated && local_dedicated != local_budget) {
        row.detail_label = "Dedicated";
        row.detail = local_dedicated;
    }
    return row;
}
