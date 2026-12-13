// The bookkeeping that keeps submissions from waiting for the GPU: list pools that grow instead of
// waiting (gpu/reuse_order.h), rings that grow instead of waiting (gpu/ring_space.h) and the console
// queue backlog's order, deferred dispatches holding what follows them (hle/d3d12/queue_backlog.h).

#include "test.h"

#include "gpu/reuse_order.h"
#include "gpu/ring_space.h"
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
    // The look started a new period, carrying what is in use; taking nothing more makes it idle.
    CHECK(s.takes == 0 && s.peak == MiB(4));
    CHECK(ring_space_look(&s, MiB(1)) == RING_SPACE_IDLE);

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
void test_submission() {
    test_reuse_order();
    test_ring_space();
    test_ring_shrink();
    test_backlog_order();
    test_backlog_holds_deferred();
    test_upload_heap_attempts();
    test_backlog_upload_gate();
}
