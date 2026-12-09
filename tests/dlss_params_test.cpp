// Conversions of FidelityFX upscale inputs to Streamline's DLSS inputs (gpu/dlss_params.h).

#include "gpu/dlss_params.h"
#include "test.h"

void test_dlss_params() {
    // Vectors in UV space: FidelityFX's scale is the render size, Streamline's is 1.
    CHECK(dlss_mvec_scale(1280.0f, 1280) == 1.0f);
    CHECK(dlss_mvec_scale(720.0f, 720) == 1.0f);
    // Vectors already in pixels: scale 1 becomes 1 / size (the plugin multiplies the size back).
    f32 back = dlss_mvec_scale(1.0f, 1280) * 1280.0f;
    CHECK(back > 0.999999f && back < 1.000001f);
    CHECK(dlss_mvec_scale(1.0f, 0) == 0.0f);

    CHECK(dlss_size_in_range(1280, 720, 640, 360, 1920, 1080));
    CHECK(dlss_size_in_range(640, 360, 640, 360, 1920, 1080)); // the limits are inside
    CHECK(!dlss_size_in_range(639, 720, 640, 360, 1920, 1080));
    CHECK(!dlss_size_in_range(1280, 1081, 640, 360, 1920, 1080));

    // Optimal render widths of 1920 wide output: performance, balanced, quality, ultra performance, DLAA.
    const u32 widths[] = {960, 1114, 1280, 640, 1920};
    CHECK(dlss_closest_width(widths, 5, 1280) == 2);
    CHECK(dlss_closest_width(widths, 5, 1000) == 0);
    CHECK(dlss_closest_width(widths, 5, 1900) == 4);
    CHECK(dlss_closest_width(widths, 5, 100) == 3);
    CHECK(dlss_closest_width(widths, 5, 1037) == 0); // equally close to 960 and 1114: the first
    CHECK(dlss_closest_width(widths, 0, 1280) == 0);
}
