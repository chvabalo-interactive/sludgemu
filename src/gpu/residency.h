#pragma once

#include "gpu/gpu.h"

// The placed-texture fast path has historically reserved 512 MiB for streaming. Scale that down
// on small budgets; the last quarter of the reserve is just two 64 MiB spare heaps on larger GPUs.
enum class GpuPressure { Unknown, Room, Tight, Critical };

inline GpuPressure gpu_pressure(const GpuVideoMemory& video, GpuPressure previous, bool discrete) {
    if (!video.local_budget)
        return GpuPressure::Unknown;
    if (!discrete) {
        // No known separate VRAM tier: preserve the placement floor and over-budget-only relief.
        if (video.local_usage > video.local_budget)
            return GpuPressure::Critical;
        return video.local_budget - video.local_usage >= MiB(512) ? GpuPressure::Room : GpuPressure::Unknown;
    }
    u64 reserve = video.local_budget / 8;
    if (reserve > MiB(512))
        reserve = MiB(512);
    u64 room = video.local_usage < video.local_budget ? video.local_budget - video.local_usage : 0;
    if (room <= reserve / 4)
        return GpuPressure::Critical;
    // Don't switch placement back and forth when releasing and refilling the two spares.
    if (previous == GpuPressure::Tight || previous == GpuPressure::Critical)
        reserve += reserve / 4;
    return room < reserve ? GpuPressure::Tight : GpuPressure::Room;
}
