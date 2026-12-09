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
}
