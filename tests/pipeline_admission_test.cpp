// The memory admission of desktop pipeline compiles: the decision alone (gpu/pipeline_admission.h).

#include "gpu/pipeline_admission.h"
#include "test.h"

void test_pipeline_admission() {
    const u64 reserve = PIPELINE_COMPILE_RESERVE, floor = PIPELINE_COMPILE_FLOOR;
    // One compile always starts, however little memory is left.
    CHECK(pipeline_compile_admissible(0, 0, reserve, floor, false, 0));
    CHECK(pipeline_compile_admissible(MiB(100), 0, reserve, floor, true, 0));
    // A second needs the floor left after the first one's reserve.
    CHECK(pipeline_compile_admissible(GiB(4), 1, reserve, floor, false, 0));
    CHECK(!pipeline_compile_admissible(GiB(4) - 1, 1, reserve, floor, false, 0));
    CHECK(pipeline_compile_admissible(GiB(8), 5, reserve, floor, false, 0));
    CHECK(!pipeline_compile_admissible(GiB(8), 6, reserve, floor, false, 0));
    // A reserve larger than what is free doesn't wrap around.
    CHECK(!pipeline_compile_admissible(GiB(2), 3, reserve, floor, true, 0));
    // Compiles made ahead yield to deferred ones something waits for, even with nothing running; those
    // something waits for don't yield to each other.
    CHECK(!pipeline_compile_admissible(GiB(64), 0, reserve, floor, false, 1));
    CHECK(!pipeline_compile_admissible(GiB(64), 2, reserve, floor, false, 1));
    CHECK(pipeline_compile_admissible(GiB(64), 2, reserve, floor, true, 3));
    CHECK(pipeline_compile_admissible(0, 0, reserve, floor, true, 3));

    // The gate: begin and end balance, and a lone compile is never held back.
    pipeline_compile_begin(nullptr, nullptr);
    pipeline_compile_end();
    printf("pipeline admission: decisions as specified\n");
}
