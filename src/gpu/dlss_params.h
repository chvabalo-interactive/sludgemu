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
