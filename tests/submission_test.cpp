// The bookkeeping that keeps submissions from waiting for the GPU: list pools that grow instead of
// waiting (gpu/reuse_order.h), rings that grow instead of waiting (gpu/ring_space.h) and the console
// queue backlog's order, deferred dispatches holding what follows them (hle/d3d12/queue_backlog.h).

#include "test.h"

#include "gpu/list_pool.h"
#include "gpu/pix_capture.h"
#include "gpu/reuse_order.h"
#include "gpu/ring_space.h"
#include "hle/d3d12/allocator_spill.h"
#include "hle/d3d12/queue_backlog.h"
#include "gpu/upload_attempt.h"

// A pool with a GPU that finishes `completed` submissions: entries come back only once theirs did.
static void test_reuse_order() {
    ReuseOrder r = {};
    bool created = false;

    // The first take makes an entry; taking again before submitting returns it again.
    u32 a = reuse_take(&r, 0, &created);
    CHECK(a == 0 && created);
    CHECK(reuse_take(&r, 0, &created) == a && !created);
    reuse_submitted(&r, a, 1);

    // GPU at 0: submission 1 runs, so the next take makes a second entry, and a third.
    u32 b = reuse_take(&r, 0, &created);
    CHECK(b == 1 && created);
    reuse_submitted(&r, b, 2);
    u32 c = reuse_take(&r, 0, &created);
    CHECK(c == 2 && created);
    reuse_submitted(&r, c, 3);
    CHECK(r.count == 3);

    // GPU at 1: the oldest (a) comes back, then b isn't done yet, so a new entry goes ahead of it.
    CHECK(reuse_take(&r, 1, &created) == a && !created);
    reuse_submitted(&r, a, 4);
    u32 d = reuse_take(&r, 1, &created);
    CHECK(d == 3 && created);
    reuse_submitted(&r, d, 5);

    // Oldest first: b (2), c (3), a (4), d (5). With the GPU at 5 they come back in that order and the
    // pool stops growing.
    u32 expected[] = {b, c, a, d, b, c};
    u64 number = 6;
    for (u32 i = 0; i < ARRAY_COUNT(expected); i++) {
        u32 e = reuse_take(&r, number - 1, &created);
        CHECK(e == expected[i] && !created);
        reuse_submitted(&r, e, number++);
    }
    CHECK(r.count == 4);

    // A GPU that stops (waiting for work submitted later) never makes a take wait: the pool grows,
    // across several capacity doublings, and every entry stays distinct.
    u64 stalled = number - 1;
    bool seen[64] = {};
    for (u32 i = 0; i < 40; i++) {
        u32 e = reuse_take(&r, stalled - 4, &created); // stuck: every entry still runs
        CHECK(e < 64 && !seen[e]);
        if (e < 64)
            seen[e] = true;
        reuse_submitted(&r, e, number++);
    }
    CHECK(r.count == 44 && reuse_capacity(&r) >= 44);

    // Once the GPU catches up the oldest entries come back first, and no more are made.
    u32 before = r.count;
    for (u32 i = 0; i < 100; i++) {
        u32 e = reuse_take(&r, number - 1, &created);
        CHECK(!created && e < r.count);
        reuse_submitted(&r, e, number++);
    }
    CHECK(r.count == before);
    reuse_free(&r);
    CHECK(!r.order && !r.submissions && !r.count);
}

// A pool with a ceiling (the page tables' lists): below it nothing waits; at it, with the GPU behind,
// the wait point is the oldest entry's submission, and once that finished the take reuses that entry.
static void test_reuse_wait_point() {
    ReuseOrder r = {};
    bool created = false;
    const u32 max_entries = 4;
    CHECK(reuse_wait_point(&r, 0, max_entries) == 0); // empty

    // GPU stalled at 0: the pool grows to the ceiling without a wait point.
    u64 number = 1;
    for (u32 i = 0; i < max_entries; i++) {
        CHECK(reuse_wait_point(&r, 0, max_entries) == 0);
        u32 e = reuse_take(&r, 0, &created);
        CHECK(created);
        reuse_submitted(&r, e, number++);
    }
    CHECK(r.count == max_entries);

    // At the ceiling: wait for the oldest (submission 1); after it, the take reuses entry 0, no growth.
    CHECK(reuse_wait_point(&r, 0, max_entries) == 1);
    CHECK(reuse_wait_point(&r, 1, max_entries) == 0);
    u32 e = reuse_take(&r, 1, &created);
    CHECK(e == 0 && !created);

    // Taken but not submitted: the oldest is free, nothing to wait for, and the take returns it again.
    CHECK(reuse_wait_point(&r, 1, max_entries) == 0);
    CHECK(reuse_take(&r, 1, &created) == e && !created);
    reuse_submitted(&r, e, number++); // 5

    // The oldest now is entry 1 (submission 2); a higher ceiling never asks for a wait.
    CHECK(reuse_wait_point(&r, 1, max_entries) == 2);
    CHECK(reuse_wait_point(&r, 1, max_entries + 1) == 0);
    CHECK(r.count == max_entries);
    reuse_free(&r);
}

static void test_ring_space() {
    RingSpace s;
    ring_space_reset(&s, 1024);
    u64 at = ~0ull;

    // Regions of one submission merge into one use; aligned starts.
    CHECK(ring_space_take(&s, 100, 16, &at) && at == 0);
    CHECK(ring_space_take(&s, 100, 256, &at) && at == 256);
    CHECK(s.count == 1 && s.uses[0].end == 356);
    ring_space_submitted(&s, 1);

    CHECK(ring_space_take(&s, 300, 16, &at) && at == 368);
    ring_space_submitted(&s, 2);
    CHECK(s.count == 2);

    // GPU at 0: nothing comes back and 400 more bytes don't fit at the end nor before the oldest
    // region: the caller grows the ring instead of waiting.
    ring_space_reclaim(&s, 0);
    CHECK(!ring_space_take(&s, 400, 16, &at));
    CHECK(s.count == 2);                                   // a failed take changes nothing
    CHECK(ring_space_take(&s, 300, 16, &at) && at == 672); // what fits still goes
    ring_space_submitted(&s, 3);

    // GPU at 1: [0, 356) comes back; the next region wraps around to 0.
    ring_space_reclaim(&s, 1);
    CHECK(s.count == 2);
    CHECK(ring_space_take(&s, 200, 16, &at) && at == 0);
    CHECK(!ring_space_take(&s, 200, 16, &at)); // would run into the region of submission 2 at 368
    ring_space_submitted(&s, 4);

    // The wrapped region (submission 4) didn't merge with the one before it.
    CHECK(s.count == 3);

    // Everything done: the ring starts over at 0.
    ring_space_reclaim(&s, 4);
    CHECK(s.count == 0 && s.head == 0);
    CHECK(ring_space_take(&s, 1024, 16, &at) && at == 0);
    CHECK(!ring_space_take(&s, 1, 1, &at)); // full
    ring_space_submitted(&s, 5);

    // Unsubmitted regions never come back, whatever the GPU finished.
    ring_space_reset(&s, 1 << 20);
    for (u32 i = 0; i < RING_SPACE_MAX_USES; i++) {
        CHECK(ring_space_take(&s, 64, 64, &at));
        ring_space_submitted(&s, 10 + i);
    }
    CHECK(s.count == RING_SPACE_MAX_USES);
    CHECK(!ring_space_take(&s, 64, 64, &at)); // no use entry left: grow
    ring_space_reclaim(&s, 10);
    CHECK(s.count == RING_SPACE_MAX_USES - 1);
    CHECK(ring_space_take(&s, 64, 64, &at));
    CHECK(ring_space_take(&s, 64, 64, &at)); // merges with the unsubmitted one before
    CHECK(s.count == RING_SPACE_MAX_USES);
    ring_space_reclaim(&s, ~0ull);
    CHECK(s.count == 1 && s.uses[s.first].submission == 0);
    // Drained means nothing in flight: an unsubmitted (sub 0) region still counts as in use
    // and holds the ring; only after it is submitted and reclaimed is the ring drained.
    CHECK(ring_space_in_use(&s) > 0);
    ring_space_submitted(&s, 9);
    ring_space_reclaim(&s, 9);
    CHECK(ring_space_in_use(&s) == 0);

    // Growth is sized by what is in use, not by the ring's size: at least in_use + bytes, grown
    // to 2*in_use + bytes, the growth term capped by soft_cap but never below the floor.
    ring_space_reset(&s, 8192);
    CHECK(ring_space_take(&s, 1000, 16, &at) && at == 0);
    CHECK(ring_space_in_use(&s) == 1000);
    CHECK(ring_space_grown_size(&s, 500, 0) == 2500);    // not 2*8192: size alone would double
    CHECK(ring_space_grown_size(&s, 500, 2000) == 2000); // growth term capped
    CHECK(ring_space_grown_size(&s, 500, 1200) == 1500); // ...never below in_use + bytes
    ring_space_submitted(&s, 1);
    ring_space_reclaim(&s, 1); // in use back to 0: only the request itself is needed
    CHECK(ring_space_in_use(&s) == 0);
    CHECK(ring_space_grown_size(&s, 500, 0) == 500);

    // In use ≈ size (the queue far behind): the same doubling as growing by size.
    ring_space_reset(&s, 1024);
    CHECK(ring_space_take(&s, 1000, 16, &at));
    CHECK(ring_space_grown_size(&s, 100, 0) == 2100);    // 2*1000 + 100, above the old 2*1024
    CHECK(ring_space_grown_size(&s, 100, 4096) == 2100); // cap above the growth term changes nothing
    CHECK(ring_space_grown_size(&s, 5000, 4096) == 6000); // cap below in_use + bytes: floor wins
    // Wrapped: replacement sized from payload in flight, not the span. Same state under the old
    // span rule would give 650 (2*300+50); payload is 200, so 450.
    ring_space_reset(&s, 1000);
    s.uses[0] = {800, 900, 1};
    s.uses[1] = {0, 100, 2};
    s.first = 0;
    s.count = 2;
    s.head = 100;
    CHECK(ring_space_in_use(&s) == 300);
    CHECK(ring_space_grown_size(&s, 50, 0) == 450);
    CHECK(ring_space_grown_size(&s, 50, 300) == 300); // soft cap bounds the growth term...
    CHECK(ring_space_grown_size(&s, 50, 180) == 250); // ...never below payload + bytes (old span floor: 350)
    // Full (head == oldest start): payload sizing applies too; the span is the whole ring.
    // Old span rule would give 2100 (2*1000+100); payload is 950, so 2000.
    ring_space_reset(&s, 1000);
    s.uses[0] = {900, 950, 1};
    s.uses[1] = {0, 900, 2};
    s.first = 0;
    s.count = 2;
    s.head = 900;
    CHECK(ring_space_in_use(&s) == 1000);
    CHECK(ring_space_grown_size(&s, 100, 0) == 2000);
    // Non-wrapped sizing unchanged even with a gap between regions (span-based, not payload).
    ring_space_reset(&s, 1000);
    s.uses[0] = {100, 150, 1};
    s.uses[1] = {200, 300, 2};
    s.first = 0;
    s.count = 2;
    s.head = 300;
    CHECK(ring_space_in_use(&s) == 200);
    CHECK(ring_space_grown_size(&s, 50, 0) == 450);
    // Reuse: repeated batches at offset 0 with no completion tracking between them; one use at
    // a time (no per-batch fence accumulation), interval peak preserved across batches.
    ring_space_reset(&s, 1024);
    u64 off = ~0ull;
    CHECK(ring_space_reuse(&s, 100, 16, &off) && off == 0 && s.count == 1 && s.peak == 100);
    ring_space_submitted(&s, 1);
    CHECK(ring_space_reuse(&s, 200, 16, &off) && off == 0 && s.count == 1 && s.peak == 200);
    ring_space_submitted(&s, 2);
    CHECK(ring_space_reuse(&s, 50, 256, &off) && off == 0 && s.count == 1 && s.peak == 200);
    ring_space_submitted(&s, 3);
    CHECK(ring_space_reuse(&s, 30, 16, &off) && off == 0 && s.count == 1 && s.peak == 200); // interval peak retained
    ring_space_submitted(&s, 4);
    u64 head_before = s.head;
    CHECK(!ring_space_reuse(&s, 2048, 16, &off)); // beyond the space: caller grows, state untouched
    CHECK(s.head == head_before && s.count == 1 && s.peak == 200);
    ring_space_move(&s, 4096); // growth: peak starts from the last batch in use (30), as in gpu_ring grow
    CHECK(s.peak == 30 && ring_space_reuse(&s, 300, 16, &off) && off == 0 && s.peak == 300);
}

// A ring a burst grew gives the memory back at the next look once the work after needs far less, whether
// or not regions are still in use, and goes altogether when nothing took from it between two looks.
static void test_ring_shrink() {
    RingSpace s;
    ring_space_reset(&s, MiB(256));
    u64 at = 0;
    u64 number = 1;

    // Nothing taken since the reset: idle.
    CHECK(ring_space_look(&s, MiB(16)) == RING_SPACE_IDLE);

    // 4 MiB submissions, two in flight at a time: peak 8 MiB, so it shrinks to 16 MiB, though a region is
    // still in use (it stays in the buffer the owner retires).
    for (u32 i = 0; i < 100; i++) {
        CHECK(ring_space_take(&s, MiB(4), 256, &at));
        ring_space_submitted(&s, number);
        ring_space_reclaim(&s, number - 1);
        number++;
    }
    CHECK(s.peak == MiB(8) && s.count == 1);
    CHECK(ring_space_in_use(&s) == MiB(4));
    CHECK(ring_space_look(&s, MiB(1)) == MiB(16));
    // The look started a new period, carrying what is in use; taking nothing more makes it idle once the
    // last period that took something is forgotten.
    CHECK(s.takes == 0 && s.peak == MiB(4));
    for (u32 i = 1; i < RING_SPACE_LOOKS; i++)
        CHECK(ring_space_look(&s, MiB(1)) == MiB(16));
    CHECK(ring_space_look(&s, MiB(1)) == RING_SPACE_IDLE);

    // A burst is remembered for as many looks, moves included, so the ring stays large enough for the next...
    ring_space_reset(&s, MiB(64));
    CHECK(ring_space_take(&s, MiB(40), 256, &at));
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(ring_space_look(&s, MiB(16)) == 0);
    ring_space_move(&s, MiB(100));
    for (u32 i = 1; i < RING_SPACE_LOOKS; i++) {
        CHECK(ring_space_take(&s, MiB(1), 256, &at));
        ring_space_submitted(&s, number);
        ring_space_reclaim(&s, number++);
        CHECK(ring_space_look(&s, MiB(16)) == 0);
    }
    CHECK(ring_space_take(&s, MiB(1), 256, &at));
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(ring_space_look(&s, MiB(16)) == MiB(16));
    // ...but no larger than RING_SPACE_KEEP.
    ring_space_reset(&s, GiB(1));
    CHECK(ring_space_take(&s, MiB(400), 256, &at));
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(ring_space_look(&s, MiB(16)) == 0);
    CHECK(ring_space_look(&s, MiB(16)) == RING_SPACE_KEEP);

    // Outstanding unsubmitted regions hold the ring against both idle release and shrink, even
    // with takes reset to 0 by a look: on an oversized ring a tiny pending region would
    // otherwise shrink-replace the buffer under the recording session. Once submitted, the
    // documented retire semantics apply again (submitted work ids out under the retired buffer).
    ring_space_reset(&s, MiB(256));
    CHECK(ring_space_take(&s, 100, 16, &at));
    CHECK(ring_space_look(&s, MiB(1)) == 0);
    CHECK(ring_space_look(&s, MiB(1)) == 0); // takes == 0 now, sub0 still outstanding
    ring_space_submitted(&s, 7);
    CHECK(ring_space_look(&s, MiB(1)) == MiB(1));
    ring_space_reclaim(&s, 7);
    CHECK(ring_space_in_use(&s) == 0);

    // Never below the least size asked for.
    ring_space_reset(&s, MiB(256));
    CHECK(ring_space_take(&s, 4096, 256, &at));
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(ring_space_look(&s, MiB(16)) == MiB(16));

    // A ring whose work uses more than a quarter of it stays.
    ring_space_reset(&s, MiB(16));
    CHECK(ring_space_take(&s, MiB(5), 256, &at));
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(s.peak == MiB(5) && ring_space_look(&s, MiB(1)) == 0);

    // Moving to new memory empties the ring but keeps what was in use as the peak: a ring that grew past
    // regions in flight isn't taken for one that needs little.
    ring_space_reset(&s, MiB(64));
    CHECK(ring_space_take(&s, MiB(60), 256, &at));
    ring_space_submitted(&s, number++);
    CHECK(!ring_space_take(&s, MiB(8), 256, &at)); // the caller grows the ring to 128 MiB
    ring_space_move(&s, MiB(128));
    CHECK(s.count == 0 && s.head == 0 && ring_space_in_use(&s) == 0 && s.peak == MiB(60));
    CHECK(ring_space_take(&s, MiB(8), 256, &at) && at == 0);
    CHECK(s.peak == MiB(60) && ring_space_look(&s, MiB(16)) == 0);

    // Use that wraps around the end counts the bytes skipped there.
    ring_space_reset(&s, 1000);
    CHECK(ring_space_take(&s, 600, 1, &at) && at == 0);
    ring_space_submitted(&s, number);
    ring_space_reclaim(&s, number++);
    CHECK(ring_space_take(&s, 300, 1, &at) && at == 0); // empty: starts over
    ring_space_submitted(&s, number++);
    CHECK(ring_space_take(&s, 500, 1, &at) && at == 300);
    ring_space_submitted(&s, number++);
    ring_space_reclaim(&s, number - 2);                 // [0, 300) done; [300, 800) in use
    CHECK(ring_space_take(&s, 250, 1, &at) && at == 0); // wraps: 200 bytes skipped at the end
    CHECK(s.peak == 1000 - 300 + 250);
    CHECK(ring_space_in_use(&s) == 1000 - 300 + 250);
}

static void test_backlog_order() {
    QueueBacklog b = {};
    CHECK(!backlog_front(&b) && !backlog_back(&b));

    // Ops come out in the order they went in, across wrap-arounds and growth; the back is the last in.
    u64 pushed = 0, popped = 0;
    for (u32 round = 0; round < 6; round++) {
        u32 push = 5 + round * 9; // grows past 16 and 32 ops while some are held
        for (u32 i = 0; i < push; i++) {
            BacklogOp* op = backlog_push(&b);
            CHECK(op && op->kind == BACKLOG_EXECUTE && !op->internal && op->count == 0 &&
                  op->upload_gen == 0 && !op->fence); // zeroed
            if (op) {
                op->number = ++pushed;
                op->internal = (pushed & 1) != 0;
                op->upload_gen = pushed * 17;
            }
            CHECK(backlog_back(&b) == op);
        }
        u32 pop = push - 2;
        for (u32 i = 0; i < pop; i++) {
            BacklogOp* op = backlog_front(&b);
            u64 want = ++popped;
            CHECK(op && op->number == want && op->internal == ((want & 1) != 0) &&
                  op->upload_gen == want * 17);
            backlog_pop(&b);
        }
    }
    CHECK(b.count == pushed - popped);
    while (BacklogOp* op = backlog_front(&b)) {
        u64 want = ++popped;
        CHECK(op->number == want && op->internal == ((want & 1) != 0) && op->upload_gen == want * 17);
        backlog_pop(&b);
    }
    CHECK(popped == pushed && b.count == 0);
    backlog_pop(&b); // popping an empty backlog does nothing
    CHECK(b.count == 0);
    backlog_free(&b);
    CHECK(!b.ops && !b.capacity);
}

// The backlog's run with a deferred dispatch whose pipeline is being made: it holds everything after it,
// signals and presents included, ready or not, until its pipeline is made; then all goes in order.
struct FakeQueue {
    bool pipeline_made; // the deferred dispatches' pipeline
    bool fence_reached; // what the waits wait for
    u64 ran[16];        // the ops' numbers, in the order run
    u32 ran_count;
};

static bool fake_ready(const BacklogOp& op, void* context) {
    const FakeQueue* q = (const FakeQueue*)context;
    if (op.kind == BACKLOG_DEFERRED)
        return q->pipeline_made;
    if (op.kind == BACKLOG_WAIT)
        return q->fence_reached;
    return true;
}

static void fake_run(BacklogOp& op, void* context) {
    FakeQueue* q = (FakeQueue*)context;
    if (q->ran_count < ARRAY_COUNT(q->ran))
        q->ran[q->ran_count++] = op.number;
}

static void test_backlog_holds_deferred() {
    QueueBacklog b = {};
    FakeQueue q = {};
    CHECK(!backlog_run_ready(&b, fake_ready, fake_run, &q)); // nothing held: nothing runs
    const BacklogKind kinds[] = {BACKLOG_EXECUTE, BACKLOG_DEFERRED, BACKLOG_EXECUTE, BACKLOG_SIGNAL,
                                 BACKLOG_PRESENT, BACKLOG_DEFERRED, BACKLOG_WAIT,    BACKLOG_EXECUTE};
    for (u32 i = 0; i < ARRAY_COUNT(kinds); i++) {
        BacklogOp* op = backlog_push(&b);
        CHECK(op);
        if (!op)
            return;
        op->kind = kinds[i];
        op->number = i + 1;
    }
    // The first op goes; the deferred dispatch stops the rest, though they are ready themselves.
    BacklogOp* stopped = backlog_run_ready(&b, fake_ready, fake_run, &q);
    CHECK(stopped && stopped->kind == BACKLOG_DEFERRED && stopped->number == 2);
    CHECK(q.ran_count == 1 && q.ran[0] == 1 && b.count == 7);
    // Looking again changes nothing while the pipeline is being made.
    CHECK(backlog_run_ready(&b, fake_ready, fake_run, &q) == stopped);
    CHECK(q.ran_count == 1);
    // Made: everything up to the wait goes in order (the second deferred dispatch's pipeline is made too).
    q.pipeline_made = true;
    stopped = backlog_run_ready(&b, fake_ready, fake_run, &q);
    CHECK(stopped && stopped->kind == BACKLOG_WAIT && stopped->number == 7);
    CHECK(q.ran_count == 6);
    for (u32 i = 0; i < q.ran_count; i++)
        CHECK(q.ran[i] == i + 1);
    // Ops held back meanwhile queue behind the wait; once it is covered, all go.
    BacklogOp* late = backlog_push(&b);
    CHECK(late);
    if (late) {
        late->kind = BACKLOG_DEFERRED;
        late->number = 9;
    }
    q.pipeline_made = false;
    CHECK(backlog_run_ready(&b, fake_ready, fake_run, &q) == stopped);
    q.fence_reached = true;
    stopped = backlog_run_ready(&b, fake_ready, fake_run, &q);
    CHECK(stopped && stopped->number == 9 && q.ran_count == 8);
    q.pipeline_made = true;
    CHECK(!backlog_run_ready(&b, fake_ready, fake_run, &q));
    CHECK(q.ran_count == 9 && b.count == 0);
    for (u32 i = 0; i < q.ran_count; i++)
        CHECK(q.ran[i] == i + 1);
    backlog_free(&b);
}

// Simulated device for the shared upload-attempt policy (gpu/upload_attempt.h): creation and
// Map outcomes are scripted per call, releases are counted per created resource.
static const HRESULT kFakeDeviceLost = (HRESULT)0x887A0005u; // DXGI_ERROR_DEVICE_REMOVED

struct FakeUploadDevice {
    HRESULT create_results[3];
    HRESULT map_results[3];
    u32 create_calls;
    u32 map_calls;
    u32 release_calls;
    u32 releases[3];
    u32 created;
    UploadHeapKind kinds[3];
};

static HRESULT fake_upload_create(void* ctx_v, const UploadHeapAttemptSpec& spec, void** out) {
    FakeUploadDevice* d = (FakeUploadDevice*)ctx_v;
    u32 call = d->create_calls;
    d->kinds[call] = spec.kind;
    d->create_calls = call + 1;
    HRESULT hr = d->create_results[call];
    if (SUCCEEDED(hr)) {
        *out = (void*)(uintptr_t)(d->created + 1);
        d->created += 1;
    }
    return hr;
}

static HRESULT fake_upload_map(void* ctx_v, void*) {
    FakeUploadDevice* d = (FakeUploadDevice*)ctx_v;
    HRESULT hr = d->map_results[d->map_calls];
    d->map_calls += 1;
    return hr;
}

static void fake_upload_release(void* ctx_v, void* resource) {
    FakeUploadDevice* d = (FakeUploadDevice*)ctx_v;
    u32 ordinal = (u32)(uintptr_t)resource - 1u;
    d->releases[ordinal] += 1;
    d->release_calls += 1;
}

static bool fake_upload_lost(HRESULT hr) {
    return hr == kFakeDeviceLost;
}

static HRESULT run_fake_upload(FakeUploadDevice* d, bool cpu_writable, bool uma, bool supported,
                               bool wc_fallback, void** out_res, UploadHeapAttemptSpec* chosen) {
    UploadHeapAttemptSpec specs[3];
    u32 n = upload_heap_attempt_specs(cpu_writable, uma, supported, wc_fallback, specs);
    UploadHeapOps ops = {fake_upload_create, fake_upload_map, fake_upload_release, fake_upload_lost, d};
    return run_upload_heap_attempts(specs, n, ops, out_res, chosen);
}
static void test_upload_heap_attempts() {
    void* res = nullptr;
    UploadHeapAttemptSpec chosen = {};
    // Supported ring: first attempt (GPU_UPLOAD) wins, nothing released.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && res != nullptr && chosen.kind == UPLOAD_HEAP_GPU_UPLOAD && chosen.local);
        CHECK(d.create_calls == 1u && d.map_calls == 1u && d.release_calls == 0u);
        CHECK(d.kinds[0] == UPLOAD_HEAP_GPU_UPLOAD);
    }
    // Unsupported ring: write-combined L0 is first, classed system memory.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, false, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_WC_L0 && !chosen.local);
        CHECK(d.kinds[0] == UPLOAD_HEAP_WC_L0 && d.create_calls == 1u && d.release_calls == 0u);
    }
    // Creation failure falls back to the next heap.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = E_FAIL;
        d.create_results[1] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_WC_L0);
        CHECK(d.create_calls == 2u && d.map_calls == 1u && d.release_calls == 0u);
        CHECK(d.kinds[0] == UPLOAD_HEAP_GPU_UPLOAD && d.kinds[1] == UPLOAD_HEAP_WC_L0);
    }
    // Map failure releases the failed resource exactly once, then falls back.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.create_results[1] = S_OK;
        d.map_results[0] = E_FAIL;
        d.map_results[1] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_WC_L0);
        CHECK(d.create_calls == 2u && d.map_calls == 2u && d.release_calls == 1u);
        CHECK(d.releases[0] == 1u && d.releases[1] == 0u);
    }
    // Every creation fails: all attempts tried, last failure returned, nothing mapped or released.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = E_FAIL;
        d.create_results[1] = E_FAIL;
        d.create_results[2] = E_FAIL;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(hr == E_FAIL && res == nullptr);
        CHECK(d.create_calls == 3u && d.map_calls == 0u && d.release_calls == 0u);
    }
    // Every Map fails: each resource released exactly once.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.create_results[1] = S_OK;
        d.create_results[2] = S_OK;
        d.map_results[0] = E_FAIL;
        d.map_results[1] = E_FAIL;
        d.map_results[2] = E_FAIL;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(hr == E_FAIL && res == nullptr);
        CHECK(d.create_calls == 3u && d.map_calls == 3u && d.release_calls == 3u);
        CHECK(d.releases[0] == 1u && d.releases[1] == 1u && d.releases[2] == 1u);
    }
    // Device loss stops the loop: no retry on creation failure...
    {
        FakeUploadDevice d = {};
        d.create_results[0] = kFakeDeviceLost;
        d.create_results[1] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(hr == kFakeDeviceLost && res == nullptr);
        CHECK(d.create_calls == 1u && d.map_calls == 0u && d.release_calls == 0u);
    }
    // ...or on Map failure (released once, then stop).
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.create_results[1] = S_OK;
        d.map_results[0] = kFakeDeviceLost;
        d.map_results[1] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, true, true, &res, &chosen);
        CHECK(hr == kFakeDeviceLost && res == nullptr);
        CHECK(d.create_calls == 1u && d.map_calls == 1u && d.release_calls == 1u);
    }
    // Shadow mode (no write-combined step), unsupported: standard upload heap only.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, false, false, false, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_UPLOAD && !chosen.local);
        CHECK(d.kinds[0] == UPLOAD_HEAP_UPLOAD && d.create_calls == 1u);
    }
    // UMA ring: standard upload heap only, even when GPU_UPLOAD is reported supported.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, true, true, true, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_UPLOAD);
        CHECK(d.kinds[0] == UPLOAD_HEAP_UPLOAD && d.create_calls == 1u);
    }
    // Non-writable (default heap) ring: single default attempt, local residency.
    {
        FakeUploadDevice d = {};
        d.create_results[0] = S_OK;
        d.map_results[0] = S_OK;
        HRESULT hr = run_fake_upload(&d, false, false, true, true, &res, &chosen);
        CHECK(SUCCEEDED(hr) && chosen.kind == UPLOAD_HEAP_DEFAULT && chosen.local);
        CHECK(d.kinds[0] == UPLOAD_HEAP_DEFAULT && d.create_calls == 1u);
    }
}
static bool fake_pending_true(void*) {
    return true;
}

static bool fake_pending_false(void*) {
    return false;
}

static bool counting_pending(void* ctx_v) {
    u32* calls = (u32*)ctx_v;
    *calls += 1;
    return true;
}

static void test_backlog_upload_gate() {
    BacklogOp op = {};
    op.kind = BACKLOG_EXECUTE;
    op.count = 1;
    op.upload_gen = 7;
    // Generation matches and nothing is pending: the drain already ran, skip.
    CHECK(!backlog_op_uploads_needed(op, false, false, 7, fake_pending_false, nullptr));
    // Generation matches but a watch mark made textures dirty meanwhile: pending decides.
    CHECK(backlog_op_uploads_needed(op, false, false, 7, fake_pending_true, nullptr));
    // Generation moved on (a release edge since the op was queued): upload without probing.
    CHECK(backlog_op_uploads_needed(op, false, false, 8, fake_pending_false, nullptr));
    // Unsynced op (generation 0) always uploads.
    op.upload_gen = 0;
    CHECK(backlog_op_uploads_needed(op, false, false, 8, fake_pending_false, nullptr));
    op.upload_gen = 7;
    // Outstanding device writes always upload first.
    CHECK(backlog_op_uploads_needed(op, false, true, 7, fake_pending_false, nullptr));
    // Copy queues and internal fence-write ops never upload.
    CHECK(!backlog_op_uploads_needed(op, true, false, 8, fake_pending_true, nullptr));
    op.internal = true;
    CHECK(!backlog_op_uploads_needed(op, false, false, 8, fake_pending_true, nullptr));
    op.internal = false;
    // Only execute-with-lists and deferred ops can need uploads.
    op.count = 0;
    CHECK(!backlog_op_uploads_needed(op, false, false, 8, fake_pending_true, nullptr));
    op.kind = BACKLOG_SIGNAL;
    op.count = 1;
    CHECK(!backlog_op_uploads_needed(op, false, false, 8, fake_pending_true, nullptr));
    op.kind = BACKLOG_DEFERRED;
    op.count = 0;
    CHECK(backlog_op_uploads_needed(op, false, false, 8, fake_pending_false, nullptr));
    // The pending probe is lazy: not called when the generation already decides.
    op.kind = BACKLOG_EXECUTE;
    op.count = 1;
    u32 calls = 0;
    CHECK(backlog_op_uploads_needed(op, false, false, 8, counting_pending, &calls));
    CHECK(calls == 0u);
    CHECK(backlog_op_uploads_needed(op, false, false, 7, counting_pending, &calls));
    CHECK(calls == 1u);
}

static void test_batched_replay() {
    ReuseOrder order = {};
    bool created;
    u32 entries[9];
    for (u32 i = 0; i < ARRAY_COUNT(entries); i++) {
        entries[i] = reuse_take(&order, 41, &created);
        CHECK(created && entries[i] != ~0u);
        reuse_stage(&order, entries[i]);
    }
    reuse_commit_batch(&order, entries, ARRAY_COUNT(entries), 43);
    // An intervening fence (including a held-back queue submission) is not completion.
    u32 next = reuse_take(&order, 42, &created);
    CHECK(created && next != ~0u);
    reuse_submitted(&order, next, 44);
    for (u32 expected : entries) {
        u32 slot = reuse_take(&order, 43, &created);
        CHECK(!created && slot == expected);
        reuse_stage(&order, slot);
    }
    reuse_commit_batch(&order, entries, ARRAY_COUNT(entries), 45);
    CHECK(reuse_take(&order, 44, &created) == next && !created);
    reuse_free(&order);
}

static void test_reuse_drop_oldest() {
    ReuseOrder r = {};
    u32 dropped = 0, moved_from = 0;
    CHECK(!reuse_drop_oldest(&r, 0, &dropped, &moved_from));

    // Grow to 6 entries (submissions 1..6), then advance oldest into the middle by reusing two.
    u32 payload[16] = {};
    bool created = false;
    u64 sub = 1;
    for (u32 i = 0; i < 6; i++) {
        u32 e = reuse_take(&r, 0, &created);
        CHECK(created && e == i);
        payload[e] = (u32)sub;
        reuse_submitted(&r, e, sub++);
    }
    // Reuse entries 0 and 1 as submissions 7 and 8; order is now [2(3), 3(4), 4(5), 5(6), 0(7), 1(8)].
    for (u32 i = 0; i < 2; i++) {
        u32 e = reuse_take(&r, 2, &created);
        CHECK(!created && e == i);
        payload[e] = (u32)sub;
        reuse_submitted(&r, e, sub++);
    }
    CHECK(r.count == 6 && r.oldest == 1 && r.order[r.oldest] == 2);

    // GPU completed through 5: entries with submissions 3, 4, 5 can be dropped; 6, 7, 8 remain in flight.
    u32 dropped_tags[6] = {};
    u32 dropped_n = 0;
    while (reuse_drop_oldest(&r, 5, &dropped, &moved_from)) {
        dropped_tags[dropped_n++] = payload[dropped];
        if (moved_from != dropped)
            payload[dropped] = payload[moved_from];
        payload[moved_from] = 0;
    }
    CHECK(dropped_n == 3 && r.count == 3);

    // Pending/in-flight indices: the wrapped oldest (submission 6) is past completed=5, so nothing
    // more drops and the remaining order/indices are untouched.
    CHECK(!reuse_drop_oldest(&r, 5, &dropped, &moved_from));
    CHECK(r.count == 3);
    CHECK(dropped_tags[0] == 3 && dropped_tags[1] == 4 && dropped_tags[2] == 5);

    // Remaining entries stay dense in 0..count-1 and preserve oldest-first order (6, 7, 8).
    bool seen[3] = {};
    for (u32 i = 0; i < r.count; i++) {
        u32 e = r.order[(r.oldest + i) % r.count];
        CHECK(e < r.count && !seen[e]);
        if (e < r.count)
            seen[e] = true;
        CHECK(r.submissions[e] == 6 + i && payload[e] == 6 + i);
    }

    // Once completed catches up, taking returns 6, 7, 8 in order without creating new entries.
    for (u32 i = 0; i < 3; i++) {
        u32 e = reuse_take(&r, 8, &created);
        CHECK(!created && payload[e] == 6 + i);
        payload[e] = (u32)sub;
        reuse_submitted(&r, e, sub++);
    }

    // Drain all remaining entries (including oldest == count wrap-around), then grow fresh again.
    u32 drained = 0;
    while (reuse_drop_oldest(&r, sub, &dropped, &moved_from)) {
        if (moved_from != dropped)
            payload[dropped] = payload[moved_from];
        payload[moved_from] = 0;
        drained++;
    }
    CHECK(drained == 3 && r.count == 0 && r.oldest == 0);
    CHECK(!reuse_drop_oldest(&r, sub, &dropped, &moved_from));

    u32 fresh = reuse_take(&r, sub, &created);
    CHECK(created && fresh == 0 && r.count == 1);
    reuse_submitted(&r, fresh, sub++);
    reuse_free(&r);
}

static void test_allocator_spill_tier() {
    CHECK(allocator_spill_tier(0) == -1);
    CHECK(allocator_spill_tier(1) == -1);
    CHECK(allocator_spill_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS - 1) == -1);
    CHECK(allocator_spill_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS) == 0);
    CHECK(allocator_spill_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS + 1) == 0);
    CHECK(allocator_spill_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS - 1) == 0);
    CHECK(allocator_spill_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS) == 1);
    CHECK(allocator_spill_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS + 1) == 1);
    CHECK(allocator_spill_tier(100) == 1);

    // Failure policy: only plain OOM may degrade a split recording to the primary (logged and
    // sticky until the next allocator Reset); device removal and other failures stay explicit.
    CHECK(allocator_spill_may_degrade(E_OUTOFMEMORY));
    CHECK(!allocator_spill_may_degrade(DXGI_ERROR_DEVICE_REMOVED));
    CHECK(!allocator_spill_may_degrade(E_INVALIDARG));
    CHECK(!allocator_spill_may_degrade(S_OK));

    // Tier choice across degraded/reset vs normal: by successful-segment ordinal normally; the
    // primary at every ordinal while degradation is sticky; a successful Reset clears both the
    // sticky flag and the count, returning to the normal primary range before tiers resume.
    CHECK(allocator_segment_tier(0, false) == -1);
    CHECK(allocator_segment_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS - 1, false) == -1);
    CHECK(allocator_segment_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS, false) == 0);
    CHECK(allocator_segment_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS - 1, false) == 0);
    CHECK(allocator_segment_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS, false) == 1);
    CHECK(allocator_segment_tier(100, false) == 1);
    CHECK(allocator_segment_tier(ALLOCATOR_PRIMARY_MAX_SEGMENTS, true) == -1);
    CHECK(allocator_segment_tier(ALLOCATOR_SPILL0_MAX_SEGMENTS, true) == -1);
    CHECK(allocator_segment_tier(100, true) == -1);
    CHECK(allocator_segment_tier(0, false) == -1); // post-reset state: cleared flag, cleared count
}

static void test_list_pool_trim_criteria() {
    CHECK(list_pool_trim_keep(0) == 6);
    CHECK(list_pool_trim_keep(2) == 6);
    CHECK(list_pool_trim_keep(3) == 7);
    CHECK(list_pool_trim_keep(20) == 24);

    const u64 grow = 100000;
    CHECK(!list_pool_trim_due(grow - 1, grow, 0, 10)); // clock skew guard
    CHECK(!list_pool_trim_due(grow + POOL_TRIM_GRACE_MS - 1, grow, 0, 10)); // grace not elapsed
    CHECK(list_pool_trim_due(grow + POOL_TRIM_GRACE_MS, grow, 0, 10));      // idle long enough
    CHECK(!list_pool_trim_due(grow + POOL_TRIM_GRACE_MS, grow, 0, POOL_TRIM_MIN_KEEP)); // at/below keep
    CHECK(!list_pool_trim_due(grow + POOL_TRIM_GRACE_MS, grow, grow + POOL_TRIM_GRACE_MS - 1000, 10)); // step gate
    CHECK(list_pool_trim_due(grow + POOL_TRIM_GRACE_MS + POOL_TRIM_STEP_MS, grow, grow + POOL_TRIM_GRACE_MS, 10));
}

static void test_list_tail_trim() {
    ListTailTrimState s = {};
    for (u32 i = 0; i < LIST_TAIL_TRIM_WINDOW - 1; i++) {
        u32 segs = (i == 0) ? 3u : ((i == 2) ? 2u : 1u);
        CHECK(list_tail_trim_on_reset(&s, segs) == 0);
    }
    CHECK(list_tail_trim_on_reset(&s, 1) == 3);
    CHECK(s.window_peak == 0 && s.resets == 0);

    // Next calm window of 1-segment recordings trims tail down to 1.
    for (u32 i = 0; i < LIST_TAIL_TRIM_WINDOW - 1; i++)
        CHECK(list_tail_trim_on_reset(&s, 1) == 0);
    CHECK(list_tail_trim_on_reset(&s, 1) == 1);

    // Zero-segment recordings still clamp keep >= 1 (segment 0 is never trimmed).
    for (u32 i = 0; i < LIST_TAIL_TRIM_WINDOW - 1; i++)
        CHECK(list_tail_trim_on_reset(&s, 0) == 0);
    CHECK(list_tail_trim_on_reset(&s, 0) == 1);
}

struct CoalesceFakeCtx {
    bool stop_at_number_enabled;
    u64 stop_at_number;
    u32 batch_calls;
    u32 batch_op_counts[16];
    u32 batch_list_counts[16];
    u64 batch_final_numbers[16];
    u32 other_calls;
    u64 other_numbers[16];
    BacklogKind other_kinds[16];
    u32 popped_total;
    u32 event_order_count;
    u64 event_order[32]; // positive = final number of batch or single op
};

static bool coalesce_fake_ready(const BacklogOp& op, void* ctx_v) {
    const CoalesceFakeCtx* c = (const CoalesceFakeCtx*)ctx_v;
    if (c->stop_at_number_enabled && op.number == c->stop_at_number)
        return false;
    return true;
}

static void coalesce_fake_exec_batch(BacklogOp* const* ops, u32 op_count, void* ctx_v) {
    CoalesceFakeCtx* c = (CoalesceFakeCtx*)ctx_v;
    u32 lists = 0;
    for (u32 i = 0; i < op_count; i++)
        lists += ops[i]->count;
    if (c->batch_calls < ARRAY_COUNT(c->batch_op_counts)) {
        c->batch_op_counts[c->batch_calls] = op_count;
        c->batch_list_counts[c->batch_calls] = lists;
        c->batch_final_numbers[c->batch_calls] = ops[op_count - 1]->number;
    }
    c->batch_calls++;
    if (c->event_order_count < ARRAY_COUNT(c->event_order))
        c->event_order[c->event_order_count++] = ops[op_count - 1]->number;
}

static void coalesce_fake_run(BacklogOp& op, void* ctx_v) {
    CoalesceFakeCtx* c = (CoalesceFakeCtx*)ctx_v;
    if (c->other_calls < ARRAY_COUNT(c->other_numbers)) {
        c->other_numbers[c->other_calls] = op.number;
        c->other_kinds[c->other_calls] = op.kind;
    }
    c->other_calls++;
    if (c->event_order_count < ARRAY_COUNT(c->event_order))
        c->event_order[c->event_order_count++] = op.number;
}

static void coalesce_fake_on_pop(u32 count, void* ctx_v) {
    CoalesceFakeCtx* c = (CoalesceFakeCtx*)ctx_v;
    c->popped_total += count;
}

static ID3D12CommandList* fake_list_ptr(uintptr_t id) {
    return (ID3D12CommandList*)(id * 0x100u);
}

static void test_backlog_coalesce_execute() {
    // 1. Consecutive ready BACKLOG_EXECUTE ops (mixed internal/empty) coalesce; non-execute ops split runs.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        auto push_exec = [&](u64 num, bool internal, u32 list_count, uintptr_t base_id) {
            BacklogOp* op = backlog_push(&b);
            CHECK(op);
            op->kind = BACKLOG_EXECUTE;
            op->internal = internal;
            op->number = num;
            op->count = list_count;
            for (u32 i = 0; i < list_count; i++)
                op->lists[i] = fake_list_ptr(base_id + i);
        };
        auto push_other = [&](BacklogKind kind, u64 num) {
            BacklogOp* op = backlog_push(&b);
            CHECK(op);
            op->kind = kind;
            op->number = num;
        };

        push_exec(1, false, 2, 1);
        push_exec(2, true, 1, 10);
        push_exec(3, false, 0, 0);
        push_other(BACKLOG_SIGNAL, 4);
        push_exec(5, false, 1, 20);
        push_exec(6, false, 2, 30);
        push_other(BACKLOG_WAIT, 7);
        push_other(BACKLOG_DEFERRED, 8);
        push_other(BACKLOG_PRESENT, 9);
        push_other(BACKLOG_UPLOAD, 10);
        push_exec(11, false, 1, 40);

        CHECK(backlog_coalesce_execute_count(&b, coalesce_fake_ready, &c) == 3u);
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(b.count == 0 && c.popped_total == 11u);
        CHECK(c.batch_calls == 3u && c.other_calls == 5u);
        CHECK(c.batch_op_counts[0] == 3u && c.batch_list_counts[0] == 3u && c.batch_final_numbers[0] == 3u);
        CHECK(c.batch_op_counts[1] == 2u && c.batch_list_counts[1] == 3u && c.batch_final_numbers[1] == 6u);
        CHECK(c.batch_op_counts[2] == 1u && c.batch_list_counts[2] == 1u && c.batch_final_numbers[2] == 11u);
        CHECK(c.other_kinds[0] == BACKLOG_SIGNAL && c.other_numbers[0] == 4u);
        CHECK(c.other_kinds[1] == BACKLOG_WAIT && c.other_numbers[1] == 7u);
        CHECK(c.other_kinds[2] == BACKLOG_DEFERRED && c.other_numbers[2] == 8u);
        CHECK(c.other_kinds[3] == BACKLOG_PRESENT && c.other_numbers[3] == 9u);
        CHECK(c.other_kinds[4] == BACKLOG_UPLOAD && c.other_numbers[4] == 10u);
        const u64 want_order[] = {3, 4, 6, 7, 8, 9, 10, 11};
        CHECK(c.event_order_count == ARRAY_COUNT(want_order));
        for (u32 i = 0; i < ARRAY_COUNT(want_order); i++)
            CHECK(c.event_order[i] == want_order[i]);
        backlog_free(&b);
    }

    // A held fence write and count can finish even when the next draw needs a page upload.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        for (u32 i = 1; i <= 4; i++) {
            BacklogOp* op = backlog_push(&b);
            op->kind = BACKLOG_EXECUTE;
            op->number = i;
            op->internal = i == 1;
            op->count = i == 2 ? 0 : 1;
            op->lists[0] = fake_list_ptr(i);
        }
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(c.batch_calls == 2 && c.batch_final_numbers[0] == 2 && c.batch_final_numbers[1] == 4);
        CHECK(c.batch_list_counts[0] == 1 && c.batch_list_counts[1] == 2 && c.popped_total == 4);
        backlog_free(&b);
    }

    // 2. Stops at unready BACKLOG_EXECUTE op and returns it; resumes once ready.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        c.stop_at_number_enabled = true;
        c.stop_at_number = 3;
        for (u32 i = 1; i <= 4; i++) {
            BacklogOp* op = backlog_push(&b);
            CHECK(op);
            op->kind = BACKLOG_EXECUTE;
            op->number = i;
            op->count = 1;
            op->lists[0] = fake_list_ptr(i);
        }
        BacklogOp* stopped = backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch,
                                                       coalesce_fake_run, coalesce_fake_on_pop, &c);
        CHECK(stopped && stopped->number == 3u && b.count == 2u && c.popped_total == 2u);
        CHECK(c.batch_calls == 1u && c.batch_op_counts[0] == 2u && c.batch_final_numbers[0] == 2u);
        c.stop_at_number_enabled = false;
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(b.count == 0u && c.popped_total == 4u && c.batch_calls == 2u && c.batch_op_counts[1] == 2u &&
              c.batch_final_numbers[1] == 4u);
        backlog_free(&b);
    }

    // 3. Enforces BACKLOG_LISTS combined list limit.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        const u32 counts[] = {40, 24, 1};
        uintptr_t next_id = 1;
        for (u32 i = 0; i < ARRAY_COUNT(counts); i++) {
            BacklogOp* op = backlog_push(&b);
            CHECK(op);
            op->kind = BACKLOG_EXECUTE;
            op->number = i + 1;
            op->count = counts[i];
            for (u32 j = 0; j < counts[i]; j++)
                op->lists[j] = fake_list_ptr(next_id++);
        }
        CHECK(backlog_coalesce_execute_count(&b, coalesce_fake_ready, &c) == 2u);
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(c.batch_calls == 2u && c.batch_op_counts[0] == 2u && c.batch_list_counts[0] == BACKLOG_LISTS &&
              c.batch_op_counts[1] == 1u && c.batch_list_counts[1] == 1u);
        backlog_free(&b);
    }

    // 4. Stops before duplicate ID3D12CommandList* pointer across ops.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        BacklogOp* op1 = backlog_push(&b);
        op1->kind = BACKLOG_EXECUTE;
        op1->number = 1;
        op1->count = 2;
        op1->lists[0] = fake_list_ptr(100);
        op1->lists[1] = fake_list_ptr(101);
        BacklogOp* op2 = backlog_push(&b);
        op2->kind = BACKLOG_EXECUTE;
        op2->number = 2;
        op2->count = 2;
        op2->lists[0] = fake_list_ptr(102);
        op2->lists[1] = fake_list_ptr(100); // duplicate of op1->lists[0]
        CHECK(backlog_coalesce_execute_count(&b, coalesce_fake_ready, &c) == 1u);
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(c.batch_calls == 2u && c.batch_op_counts[0] == 1u && c.batch_op_counts[1] == 1u);
        backlog_free(&b);
    }

    // 5. Stops before non-monotonic op.number < prev_number.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        const u64 nums[] = {10, 12, 11, 13};
        for (u32 i = 0; i < ARRAY_COUNT(nums); i++) {
            BacklogOp* op = backlog_push(&b);
            op->kind = BACKLOG_EXECUTE;
            op->number = nums[i];
            op->count = 1;
            op->lists[0] = fake_list_ptr(200 + i);
        }
        CHECK(backlog_coalesce_execute_count(&b, coalesce_fake_ready, &c) == 2u);
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(c.batch_calls == 2u && c.batch_final_numbers[0] == 12u && c.batch_final_numbers[1] == 13u);
        backlog_free(&b);
    }

    // 6. Works cleanly across circular ring wrap-around.
    {
        QueueBacklog b = {};
        CoalesceFakeCtx c = {};
        for (u32 i = 0; i < 12; i++) {
            BacklogOp* op = backlog_push(&b);
            op->kind = BACKLOG_EXECUTE;
            op->number = i + 1;
            backlog_pop(&b);
        }
        CHECK(b.first == 12u && b.capacity == 16u && b.count == 0u);
        for (u32 i = 0; i < 8; i++) { // wraps across index 15 -> 0..3
            BacklogOp* op = backlog_push(&b);
            op->kind = BACKLOG_EXECUTE;
            op->number = 100 + i;
            op->count = 1;
            op->lists[0] = fake_list_ptr(300 + i);
        }
        CHECK(backlog_coalesce_execute_count(&b, coalesce_fake_ready, &c) == 8u);
        CHECK(!backlog_run_ready_batched(&b, coalesce_fake_ready, coalesce_fake_exec_batch, coalesce_fake_run,
                                         coalesce_fake_on_pop, &c));
        CHECK(b.count == 0u && c.batch_calls == 1u && c.batch_op_counts[0] == 8u &&
              c.batch_list_counts[0] == 8u && c.batch_final_numbers[0] == 107u && c.popped_total == 8u);
        backlog_free(&b);
    }
}


static void test_pix_capture_clock() {
    PixCapture state;
    {
        PixDriverCall ordinary(state);
        CHECK(!state.stalled(1));
    }
    state.requested(100);
    CHECK(!state.stalled(10));
    {
        PixDriverCall present(state);
        CHECK(state.stalled(10));
    }
    state.presented(false);
    CHECK(!state.stalled(20));
    {
        PixDriverCall execute(state);
        {
            PixDriverCall concurrent(state);
            CHECK(state.stalled(30));
        }
        CHECK(state.stalled(40));
        CHECK(!state.stalled(100)); // a hung driver cannot stop the title clock indefinitely
    }
    state.presented(false);
    {
        PixDriverCall ordinary(state);
        CHECK(!state.stalled(110));
    }
    state.requested(250);
    state.presented(true);
    PixDriverCall after_failure(state);
    CHECK(!state.stalled(120));
}

void test_submission() {
    test_pix_capture_clock();
    test_reuse_order();
    test_reuse_wait_point();
    test_reuse_drop_oldest();
    test_batched_replay();
    test_ring_space();
    test_ring_shrink();
    test_backlog_order();
    test_backlog_holds_deferred();
    test_backlog_coalesce_execute();
    test_upload_heap_attempts();
    test_backlog_upload_gate();
    test_allocator_spill_tier();
    test_list_tail_trim();
    test_list_pool_trim_criteria();
}
