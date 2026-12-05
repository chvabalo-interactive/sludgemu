#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/page_tables.h"

// Clock values titles ask GPU work to write to memory in place of an immediate value (console
// bottom-of-pipe and top-of-pipe value writes with a timestamp flag): titles time their GPU frames with
// them, and dynamic resolution misbehaves on zeros.
//
// A GPU timestamp is a desktop timestamp query resolved into the destination: in the units of the desktop
// queue's timestamp frequency, which is what console queues report to titles (GetTimestampFrequency is
// passed through).
//
// A system timestamp is the system clock at the time of the GPU's timestamp. Assumed unit: performance
// counter ticks (QueryPerformanceCounter), the system clock titles read on the CPU, which is the host's
// here. The timestamp query is resolved into scratch memory and converted there by a small compute
// shader (shaders/timestamp_convert.hlsl) using the queues' clock calibration (GetClockCalibration),
// taken again at most every second while system timestamps are written.

// Creates the query heaps and the conversion pipeline. Without them, timestamp writes are refused.
bool gpu_timestamps_init(ID3D12Device* device);

// Records a write of the GPU timestamp (`system`: the system clock) at `dst` (8-byte aligned) and, when
// `window` isn't null, at the same memory through a window (see gpu_window_translate). Lists of `type`:
// copy lists take GPU timestamps only (where the device has copy queue timestamps). System timestamps
// need 8 bytes of scratch memory (`scratch` at `scratch_offset`, 8-byte aligned) the list may write for
// unordered access; they set a compute pipeline and root signature of their own (`*compute_state_lost`),
// which drops the compute root arguments. False (logged once) if the write can't be recorded.
bool gpu_timestamp_write(ID3D12GraphicsCommandList7* list, D3D12_COMMAND_LIST_TYPE type, bool system,
                         const GpuAddress& dst, const GpuAddress* window, ID3D12Resource* scratch,
                         u64 scratch_offset, bool* compute_state_lost);

// Timestamp writes recorded since the last call: GPU ones and system ones.
void gpu_timestamp_counts(u32* gpu, u32* system);

// --- the conversion (pure, unit tested; the shader computes the same) ---

// System clock = system_reference + (gpu - gpu_reference) * ratio / 2^32, where ratio is system clock
// ticks per GPU tick in 32.32 fixed point.
struct TimestampConversion {
    u64 gpu_reference;
    u64 system_reference;
    u64 ratio;
};

// The conversion for a calibration (a GPU timestamp and the system clock at the same time) and both
// frequencies. False if they can't be converted (no frequency, or a system clock of 2^32 Hz or more).
inline bool timestamp_conversion(u64 gpu_reference, u64 gpu_frequency, u64 system_reference,
                                 u64 system_frequency, TimestampConversion* out) {
    if (!gpu_frequency || !system_frequency || system_frequency >> 32)
        return false;
    out->gpu_reference = gpu_reference;
    out->system_reference = system_reference;
    out->ratio = (system_frequency << 32) / gpu_frequency;
    return true;
}

// (a * b) >> 32, of the full 128-bit product, kept to 64 bits: the partial products of the 32-bit halves
// only ever lose bits above the result's.
inline u64 timestamp_mul_shift32(u64 a, u64 b) {
    u64 al = a & 0xffffffffu, ah = a >> 32;
    u64 bl = b & 0xffffffffu, bh = b >> 32;
    return (ah * bh << 32) + ah * bl + al * bh + (al * bl >> 32);
}

inline u64 timestamp_to_system(const TimestampConversion& c, u64 gpu) {
    if (gpu >= c.gpu_reference)
        return c.system_reference + timestamp_mul_shift32(gpu - c.gpu_reference, c.ratio);
    return c.system_reference - timestamp_mul_shift32(c.gpu_reference - gpu, c.ratio);
}
