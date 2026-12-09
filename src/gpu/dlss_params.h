#pragma once

#include "common/types.h"

// Conversions between the upscale inputs a title gives FidelityFX and what Streamline's DLSS plugin takes.

// FidelityFX: pixel motion = vector * scale (the render size for vectors in UV space, 1 for pixel vectors).
// Streamline: mvecScale normalizes the vectors to [-1,1], and the plugin multiplies it by the render size.
inline f32 dlss_mvec_scale(f32 ffx_scale, u32 render_size) {
    return render_size ? ffx_scale / (f32)render_size : 0.0f;
}

// Whether a render size lies in the range DLSS reports for an output size (Streamline's min/max settings).
inline bool dlss_size_in_range(u32 width, u32 height, u32 min_width, u32 min_height, u32 max_width,
                               u32 max_height) {
    return width >= min_width && width <= max_width && height >= min_height && height <= max_height;
}

// The index of the optimal render width closest to `render_width` (the first of equally close ones).
inline u32 dlss_closest_width(const u32* optimal_widths, u32 count, u32 render_width) {
    u32 best = 0;
    u32 best_distance = 0xffffffffu;
    for (u32 i = 0; i < count; i++) {
        u32 w = optimal_widths[i];
        u32 distance = w > render_width ? w - render_width : render_width - w;
        if (distance < best_distance) {
            best_distance = distance;
            best = i;
        }
    }
    return best;
}
