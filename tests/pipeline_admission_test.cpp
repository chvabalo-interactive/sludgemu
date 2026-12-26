// The memory admission of desktop pipeline compiles: the decision alone (gpu/pipeline_admission.h).

#include "gpu/pipeline_admission.h"
#include "gpu/shader_schedule.h"
#include "test.h"

void test_pipeline_admission() {
    const u64 reserve = PIPELINE_COMPILE_RESERVE;
    const u64 budget = shader_schedule_for(20, GiB(16)).compile_budget;
    CHECK(pipeline_retention_slots(budget, GiB(30), GiB(8)) == budget / MiB(1));
    CHECK(!pipeline_retention_slots(budget, GiB(30), PIPELINE_COMPILE_FLOOR));
    CHECK(!pipeline_retention_slots(budget, MiB(512), GiB(10)));
    CHECK(pipeline_retention_slots(budget, PIPELINE_COMPILE_FLOOR + MiB(8), GiB(10)) == 8);
    // One compile always starts, however little memory is left.
    CHECK(pipeline_compile_admissible(0, 0, 0, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0,
                                      PIPELINE_NO_HELD_RANK, 0));
    CHECK(pipeline_compile_admissible(MiB(100), 0, 0, reserve, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 0,
                                      PIPELINE_NO_HELD_RANK, 0));
    // A large page file doesn't buy physical room for another driver compiler. A queue
    // front can still pass a speculative job, but a second bypass must wait.
    const u64 tight = pipeline_compile_available(GiB(23), MiB(651));
    CHECK(!pipeline_compile_admissible(tight, 1, reserve, reserve, COMPILE_WANTED, PIPELINE_NO_HELD_RANK,
                                       0, PIPELINE_NO_HELD_RANK, 0));
    CHECK(pipeline_compile_admissible(tight, 1, reserve, reserve, COMPILE_HELD, 0, 0, PIPELINE_NO_HELD_RANK, 0));
    CHECK(!pipeline_compile_admissible(tight, 2, 2 * reserve, reserve, COMPILE_HELD, 1, 0, 0, 1));
    CHECK(!pipeline_compile_fits(pipeline_compile_available(GiB(2), GiB(16)), reserve, reserve, COMPILE_WANTED));
    CHECK(pipeline_compile_fits(pipeline_compile_available(GiB(16), GiB(3)), reserve, reserve, COMPILE_WANTED));
    // A second needs the floor left after the first one's reserve.
    CHECK(pipeline_compile_admissible(GiB(4), 1, reserve, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 0,
                                      PIPELINE_NO_HELD_RANK, 0));
    CHECK(!pipeline_compile_admissible(GiB(4) - 1, 1, reserve, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK,
                                       0, PIPELINE_NO_HELD_RANK, 0));
    CHECK(pipeline_compile_admissible(GiB(8), 5, 5 * reserve, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK,
                                      0, PIPELINE_NO_HELD_RANK, 0));
    CHECK(!pipeline_compile_admissible(GiB(8), 6, 6 * reserve, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK,
                                       0, PIPELINE_NO_HELD_RANK, 0));
    // A reserve larger than what is free doesn't wrap around.
    CHECK(!pipeline_compile_admissible(GiB(2), 3, 3 * reserve, reserve, COMPILE_WANTED, PIPELINE_NO_HELD_RANK,
                                       0, PIPELINE_NO_HELD_RANK, 0));
    // Compiles made ahead yield to deferred ones something waits for, even with nothing running; those
    // something waits for don't yield to each other.
    CHECK(!pipeline_compile_admissible(GiB(64), 0, 0, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK, 1,
                                       PIPELINE_NO_HELD_RANK, 0));
    CHECK(!pipeline_compile_admissible(GiB(64), 2, 2 * reserve, reserve, COMPILE_AHEAD, PIPELINE_NO_HELD_RANK,
                                       1, PIPELINE_NO_HELD_RANK, 0));
    CHECK(pipeline_compile_admissible(GiB(64), 2, 2 * reserve, reserve, COMPILE_WANTED, PIPELINE_NO_HELD_RANK,
                                      3, PIPELINE_NO_HELD_RANK, 0));
    CHECK(pipeline_compile_admissible(0, 0, 0, reserve, COMPILE_WANTED, PIPELINE_NO_HELD_RANK, 3,
                                      PIPELINE_NO_HELD_RANK, 0));

    // A compile a queue holds work back for starts whatever runs besides, unless an older such one runs.
    CHECK(pipeline_compile_admissible(0, 4, 4 * reserve, reserve, COMPILE_HELD, 5, 2, PIPELINE_NO_HELD_RANK,
                                      0));
    CHECK(!pipeline_compile_admissible(0, 4, 4 * reserve, reserve, COMPILE_HELD, 5, 0, 3, 0));
    CHECK(pipeline_compile_admissible(GiB(64), 4, 4 * reserve, reserve, COMPILE_HELD, 5, 0, 3, 0));
    // Younger held compiles running don't keep an older one waiting.
    CHECK(pipeline_compile_admissible(0, 4, 4 * reserve, reserve, COMPILE_HELD, 2, 0, 3, 0));
    // But only one starts past the memory check at a time; with memory to spare, any starts.
    CHECK(!pipeline_compile_admissible(0, 4, 4 * reserve, reserve, COMPILE_HELD, 2, 0, 3, 1));
    CHECK(pipeline_compile_admissible(GiB(64), 4, 4 * reserve, reserve, COMPILE_HELD, 2, 0, 3, 1));

    // What the title waits for keeps less memory free than what is made ahead.
    CHECK(pipeline_compile_fits(GiB(4), reserve, reserve, COMPILE_AHEAD));
    CHECK(!pipeline_compile_fits(GiB(4) - 1, reserve, reserve, COMPILE_AHEAD));
    CHECK(pipeline_compile_fits(GiB(3), reserve, reserve, COMPILE_WANTED));
    CHECK(!pipeline_compile_fits(GiB(3) - 1, reserve, reserve, COMPILE_WANTED));
    // Graphics pipelines count for their size, compute ones and the largest for all of the reserve.
    CHECK(pipeline_compile_reserve(false, KiB(100)) == MiB(300));
    CHECK(pipeline_compile_reserve(false, MiB(1)) == reserve &&
          pipeline_compile_reserve(true, KiB(1)) == reserve);

    // The gate: begin and end balance, and a lone compile is never held back.
    pipeline_compile_begin(reserve, nullptr, nullptr);
    pipeline_compile_end(reserve);
    // A speculative request must not inherit the unconditional progress slot
    // even if no compiler is running. This exceeds physical RAM on Windows.
    CHECK(!pipeline_compile_try_background(UINT64_MAX - PIPELINE_COMPILE_FLOOR));
    printf("pipeline admission: decisions as specified\n");
}
