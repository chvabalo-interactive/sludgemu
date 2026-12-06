// The memory admission of desktop pipeline compiles: the decision alone (gpu/pipeline_admission.h).

#include "gpu/pipeline_admission.h"
#include "test.h"

void test_pipeline_admission() {
    const u64 reserve = PIPELINE_COMPILE_RESERVE, floor = PIPELINE_COMPILE_FLOOR;
    // One compile always starts, however little memory is left.
    CHECK(pipeline_compile_admissible(0, 0, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    CHECK(pipeline_compile_admissible(MiB(100), 0, reserve, floor, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    // A second needs the floor left after the first one's reserve.
    CHECK(pipeline_compile_admissible(GiB(4), 1, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    CHECK(!pipeline_compile_admissible(GiB(4) - 1, 1, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    CHECK(pipeline_compile_admissible(GiB(8), 5, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    CHECK(!pipeline_compile_admissible(GiB(8), 6, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    // A reserve larger than what is free doesn't wrap around.
    CHECK(!pipeline_compile_admissible(GiB(2), 3, reserve, floor, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 0, PIPELINE_NO_HELD_RANK));
    // Compiles made ahead yield to deferred ones something waits for, even with nothing running; those
    // something waits for don't yield to each other.
    CHECK(!pipeline_compile_admissible(GiB(64), 0, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 1, PIPELINE_NO_HELD_RANK));
    CHECK(!pipeline_compile_admissible(GiB(64), 2, reserve, floor, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 1, PIPELINE_NO_HELD_RANK));
    CHECK(pipeline_compile_admissible(GiB(64), 2, reserve, floor, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 3, PIPELINE_NO_HELD_RANK));
    CHECK(pipeline_compile_admissible(0, 0, reserve, floor, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 3, PIPELINE_NO_HELD_RANK));

    // A compile a queue holds work back for starts whatever runs besides, unless an older such one runs.
    CHECK(pipeline_compile_admissible(0, 4, reserve, floor, COMPILE_HELD, 5, 2, PIPELINE_NO_HELD_RANK));
    CHECK(!pipeline_compile_admissible(0, 4, reserve, floor, COMPILE_HELD, 5, 0, 3));
    CHECK(pipeline_compile_admissible(GiB(64), 4, reserve, floor, COMPILE_HELD, 5, 0, 3));
    // Younger held compiles running don't keep an older one waiting.
    CHECK(pipeline_compile_admissible(0, 4, reserve, floor, COMPILE_HELD, 2, 0, 3));
    // A second held compile uses half the floor so back-to-back held dispatches overlap under moderate RAM,
    // while non-held compiles still require the full floor.
    CHECK(pipeline_compile_admissible(reserve + floor / 2, 1, reserve, floor, COMPILE_HELD, 5, 0, 3));
    CHECK(!pipeline_compile_admissible(reserve + floor / 2 - 1, 1, reserve, floor, COMPILE_HELD, 5, 0, 3));
    CHECK(!pipeline_compile_admissible(reserve + floor / 2, 1, reserve, floor, COMPILE_WANTED,
                                       PIPELINE_NO_HELD_RANK, 0, 3));

    // The gate: begin and end balance, and a lone compile is never held back.
    pipeline_compile_begin(nullptr, nullptr);
    pipeline_compile_end();
    printf("pipeline admission: decisions as specified\n");
}
