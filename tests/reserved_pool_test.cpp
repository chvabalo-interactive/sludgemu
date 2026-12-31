// Placed-view reserved texture recycle pool (hle/d3d12/reserved_pool.h).

#include <stdlib.h>

#include "hle/d3d12/reserved_pool.h"
#include "test.h"

static D3D12_RESOURCE_DESC1 make_desc1(D3D12_RESOURCE_DIMENSION dim, u64 w, u32 h, u16 depth, u16 mips,
                                       DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_RESOURCE_DESC1 d = {};
    d.Dimension = dim;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = depth;
    d.MipLevels = mips;
    d.Format = fmt;
    d.SampleDesc = {1, 0};
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = flags;
    return d;
}

static D3D12_RESOURCE_DESC make_desc0(D3D12_RESOURCE_DIMENSION dim, u64 w, u32 h, u16 depth, u16 mips,
                                      DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = dim;
    d.Alignment = 65536;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = depth;
    d.MipLevels = mips;
    d.Format = fmt;
    d.SampleDesc = {1, 0};
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Flags = flags;
    return d;
}

static void test_reserved_keys() {
    ReservedTextureKey k1 = {}, k0 = {};
    D3D12_RESOURCE_DESC1 d1 = make_desc1(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1024, 512, 1, 0, DXGI_FORMAT_BC1_UNORM);
    D3D12_RESOURCE_DESC d0 = make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1024, 512, 1, 11, DXGI_FORMAT_BC1_UNORM);
    CHECK(reserved_texture_key_from_desc1(d1, &k1));
    CHECK(reserved_texture_key_from_desc(d0, &k0));
    CHECK(k1.mip_levels == 11);
    CHECK(reserved_texture_key_equal(k1, k0));
    CHECK(reserved_texture_key_hash(k1) == reserved_texture_key_hash(k0));

    // 3D texture full mip count uses depth as well.
    D3D12_RESOURCE_DESC1 d3 = make_desc1(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 32, 16, 128, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    ReservedTextureKey k3 = {};
    CHECK(reserved_texture_key_from_desc1(d3, &k3));
    CHECK(k3.mip_levels == 8);

    // Reject MSAA, non-2D/3D, non-64KB layout, sampler feedback.
    D3D12_RESOURCE_DESC1 msaa = d1;
    msaa.SampleDesc.Count = 4;
    CHECK(!reserved_texture_key_from_desc1(msaa, &k1));

    D3D12_RESOURCE_DIMENSION tex1d = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    D3D12_RESOURCE_DESC1 d1d = d1;
    d1d.Dimension = tex1d;
    CHECK(!reserved_texture_key_from_desc1(d1d, &k1));

    D3D12_RESOURCE_DESC1 fb = d1;
    fb.SamplerFeedbackMipRegion.Width = 4;
    CHECK(!reserved_texture_key_from_desc1(fb, &k1));

    D3D12_RESOURCE_DESC bad_layout = d0;
    bad_layout.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    CHECK(!reserved_texture_key_from_desc(bad_layout, &k0));
}

struct MockPoolCtx {
    u64 completed;
    bool locked;
    u32 point_while_locked;
};

static void mock_lock(void* raw, bool acquire) {
    ((MockPoolCtx*)raw)->locked = acquire;
}

static bool mock_point_reached(const GpuRetirePoint& pt, void* raw) {
    MockPoolCtx* c = (MockPoolCtx*)raw;
    if (c->locked)
        c->point_while_locked++; // drain must query points outside the pool lock
    return pt.after[0] <= c->completed;
}

static GpuRetirePoint make_point(u64 v) {
    GpuRetirePoint p = {};
    p.after[0] = v;
    return p;
}

static u32 drain_pool(ReservedTexturePool* pool, MockPoolCtx* ctx, u64 now_ms, void** rel, u32* rel_n,
                      void** ret, u32* ret_n, ReservedPoolRequest* request = nullptr) {
    *rel_n = 0;
    *ret_n = 0;
    return reserved_pool_drain_pending(pool, now_ms, mock_lock, mock_point_reached, ctx, rel, rel_n,
                                       RESERVED_POOL_DRAIN_MAX, ret, ret_n, RESERVED_POOL_DRAIN_MAX, request);
}

static void test_pending_drain_and_defer() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    ReservedTextureKey kA = {}, kB = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1024, 1024, 1, 9, DXGI_FORMAT_BC1_UNORM), &kA));
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, 1, 8, DXGI_FORMAT_BC7_UNORM), &kB));

    void* r1 = (void*)(uintptr_t)0x1001;
    void* r2 = (void*)(uintptr_t)0x1002;
    void* r3 = (void*)(uintptr_t)0x1003;
    void* overflow = nullptr;

    // Points are not monotonic in push order: r1 (pushed first) retires against a later point.
    reserved_pool_push_pending(pool, r1, kA, make_point(20), 100, &overflow);
    CHECK(overflow == nullptr);
    reserved_pool_push_pending(pool, r2, kB, make_point(10), 100, &overflow);
    CHECK(overflow == nullptr);
    reserved_pool_push_pending(pool, r3, kA, make_point(10), 100, &overflow);
    CHECK(overflow == nullptr);
    CHECK(pool->pending_count == 3);

    void* rel[RESERVED_POOL_DRAIN_MAX];
    void* ret[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0, ret_n = 0;

    // Nothing reached yet: nothing promotes or ejects, and points are queried unlocked.
    MockPoolCtx ctx = {5, false, 0};
    CHECK(drain_pool(pool, &ctx, 105, rel, &rel_n, ret, &ret_n) == 0);
    CHECK(pool->pending_count == 3);
    CHECK(pool->ready_count == 0);
    CHECK(ctx.point_while_locked == 0);

    // Point 10 reached: r2 and r3 promote without convoying behind unreached r1.
    ctx.completed = 10;
    CHECK(drain_pool(pool, &ctx, 110, rel, &rel_n, ret, &ret_n) == 2);
    CHECK(pool->ready_count == 2);
    CHECK(pool->pending_count == 1); // only r1 remains
    CHECK(ret_n == 0);
    CHECK(reserved_pool_pop_ready(pool, kB) == r2);
    CHECK(reserved_pool_pop_ready(pool, kA) == r3);

    // Rapid drains inside the grace window must not eject unreached r1.
    for (u32 i = 0; i < 32; i++) {
        CHECK(drain_pool(pool, &ctx, 120 + i * 2, rel, &rel_n, ret, &ret_n) == 0);
        CHECK(ret_n == 0);
        CHECK(pool->pending_count == 1);
    }

    // Point 20 reached: r1 promotes.
    ctx.completed = 20;
    CHECK(drain_pool(pool, &ctx, 200, rel, &rel_n, ret, &ret_n) == 1);
    CHECK(reserved_pool_pop_ready(pool, kA) == r1);
    CHECK(ctx.point_while_locked == 0);

    // Miss counting is the pop caller's choice: suppressed pops do not count.
    u64 misses = pool->misses;
    CHECK(reserved_pool_pop_ready(pool, kA, false) == nullptr);
    CHECK(pool->misses == misses);
    CHECK(reserved_pool_pop_ready(pool, kA, true) == nullptr);
    CHECK(pool->misses == misses + 1);

    free(pool);

    // Aged fallback: an entry whose point never reaches ejects once RESERVED_POOL_MAX_DEFER_MS
    // passes, even when it sits beyond the first drain batch in slot order (aged-first snapshot).
    pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;
    void* filler[RESERVED_POOL_DRAIN_MAX + 8];
    for (u32 i = 0; i < ARRAY_COUNT(filler); i++) {
        filler[i] = (void*)(uintptr_t)(0x3000 + i);
        reserved_pool_push_pending(pool, filler[i], kA, make_point(9999), 4600, &overflow);
        CHECK(overflow == nullptr);
    }
    void* aged = (void*)(uintptr_t)0x3BAD;
    reserved_pool_push_pending(pool, aged, kA, make_point(9999), 100, &overflow);
    CHECK(overflow == nullptr);
    CHECK(pool->pending_count == ARRAY_COUNT(filler) + 1);

    MockPoolCtx ctx2 = {0, false, 0};
    CHECK(drain_pool(pool, &ctx2, 100 + RESERVED_POOL_MAX_DEFER_MS, rel, &rel_n, ret, &ret_n) == 1);
    CHECK(ret_n == 1 && ret[0] == aged);
    CHECK(rel_n == 0);
    CHECK(pool->pending_count == ARRAY_COUNT(filler));

    free(pool);
}

static void test_pending_slots_and_overflow() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    ReservedTextureKey kSame = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 256, 256, 1, 7, DXGI_FORMAT_BC7_UNORM), &kSame));

    // A snapshot candidate goes stale after its slot is taken and reused (generation bump).
    void* first = (void*)(uintptr_t)0x4001;
    void* overflow = nullptr;
    reserved_pool_push_pending(pool, first, kSame, make_point(1), 100, &overflow);
    CHECK(overflow == nullptr);
    ReservedPendingCandidate cand[4] = {};
    CHECK(reserved_pool_snapshot_pending(pool, 100, cand, ARRAY_COUNT(cand)) == 1);
    CHECK(cand[0].resource == first);
    CHECK(reserved_pool_take_pending(pool, cand[0]));
    CHECK(!reserved_pool_take_pending(pool, cand[0])); // already released
    void* second = (void*)(uintptr_t)0x4002;
    reserved_pool_push_pending(pool, second, kSame, make_point(2), 101, &overflow);
    CHECK(overflow == nullptr);
    CHECK(!reserved_pool_take_pending(pool, cand[0])); // stale generation never matches the new entry
    CHECK(pool->pending_count == 1);

    // Fill pending to capacity (the entry above included) and verify oldest-first overflow.
    for (u32 i = 1; pool->pending_count < RESERVED_POOL_PENDING_CAP; i++) {
        reserved_pool_push_pending(pool, (void*)(uintptr_t)(0x50000 + i), kSame, make_point(i + 1), 100 + i,
                                   &overflow);
        CHECK(overflow == nullptr);
    }
    reserved_pool_push_pending(pool, (void*)(uintptr_t)0x77777, kSame, make_point(99999), 99999, &overflow);
    CHECK(overflow == second); // oldest retirement time (101) evicted
    CHECK(pool->pending_count == RESERVED_POOL_PENDING_CAP);
    CHECK(pool->evicted_pending == 1);

    free(pool);
}

static void test_lifo_lru_and_overflow() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    // LIFO reuse within same key.
    ReservedTextureKey kSame = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 256, 256, 1, 7, DXGI_FORMAT_BC7_UNORM), &kSame));
    void* ev = nullptr;
    reserved_pool_insert_ready(pool, (void*)(uintptr_t)0x2001, kSame, &ev);
    CHECK(ev == nullptr);
    reserved_pool_insert_ready(pool, (void*)(uintptr_t)0x2002, kSame, &ev);
    CHECK(ev == nullptr);
    CHECK(reserved_pool_pop_ready(pool, kSame) == (void*)(uintptr_t)0x2002);
    CHECK(reserved_pool_pop_ready(pool, kSame) == (void*)(uintptr_t)0x2001);
    CHECK(reserved_pool_pop_ready(pool, kSame) == nullptr);

    // Fill ready pool to RESERVED_POOL_READY_CAP with distinct shapes and verify LRU eviction order.
    for (u32 i = 0; i < RESERVED_POOL_READY_CAP; i++) {
        ReservedTextureKey k = {};
        CHECK(reserved_texture_key_from_desc(
            make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64 + (u64)i * 4, 64, 1, 1, DXGI_FORMAT_BC1_UNORM), &k));
        reserved_pool_insert_ready(pool, (void*)(uintptr_t)(0x10000 + i), k, &ev);
        CHECK(ev == nullptr);
    }
    CHECK(pool->ready_count == RESERVED_POOL_READY_CAP);

    ReservedTextureKey kExtra = {};
    CHECK(reserved_texture_key_from_desc(make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                                    64 + (u64)RESERVED_POOL_READY_CAP * 4, 64, 1, 1,
                                                    DXGI_FORMAT_BC1_UNORM),
                                         &kExtra));
    reserved_pool_insert_ready(pool, (void*)(uintptr_t)0x99999, kExtra, &ev);
    CHECK(ev == (void*)(uintptr_t)0x10000); // oldest inserted was evicted
    CHECK(pool->ready_count == RESERVED_POOL_READY_CAP);
    CHECK(pool->evicted_ready == 1);
    CHECK(reserved_pool_pop_ready(pool, kExtra) == (void*)(uintptr_t)0x99999);
    CHECK(pool->ready_count == RESERVED_POOL_READY_CAP - 1);

    free(pool);
}

static void test_per_key_cap_and_lru_tail_reinsert() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    ReservedTextureKey kRare = {}, kFlood = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 2048, 1024, 1, 10, DXGI_FORMAT_BC5_UNORM), &kRare));
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, 1, 8, DXGI_FORMAT_BC7_UNORM), &kFlood));

    void* ev = nullptr;
    void* rare_res = (void*)(uintptr_t)0xA001;
    reserved_pool_insert_ready(pool, rare_res, kRare, &ev);
    CHECK(ev == nullptr);

    // Flooding one common shape caps it at RESERVED_POOL_PER_KEY_CAP and evicts its own oldest
    // entries without ever disturbing the rare shape.
    for (u32 i = 0; i < RESERVED_POOL_PER_KEY_CAP + 32u; i++) {
        void* res = (void*)(uintptr_t)(0xB0000 + i);
        reserved_pool_insert_ready(pool, res, kFlood, &ev);
        if (i < RESERVED_POOL_PER_KEY_CAP)
            CHECK(ev == nullptr);
        else
            CHECK(ev == (void*)(uintptr_t)(0xB0000 + (i - RESERVED_POOL_PER_KEY_CAP)));
    }
    CHECK(pool->ready_count == 1u + RESERVED_POOL_PER_KEY_CAP);
    CHECK(pool->evicted_ready == 32u);
    CHECK(reserved_pool_key_count(pool, kFlood) == RESERVED_POOL_PER_KEY_CAP);
    CHECK(reserved_pool_pop_ready(pool, kRare) == rare_res);

    // Drain guard: with release_cap == 0, promoting a reached entry whose key is already at
    // RESERVED_POOL_PER_KEY_CAP (even while ready_count < RESERVED_POOL_READY_CAP) must leave it
    // pending instead of overflowing out_release.
    void* overflow = nullptr;
    void* capped_pend = (void*)(uintptr_t)0xC001;
    reserved_pool_push_pending(pool, capped_pend, kFlood, make_point(5), 100, &overflow);
    CHECK(overflow == nullptr);
    MockPoolCtx ctx = {10, false, 0};
    void* ret[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0, ret_n = 0;
    CHECK(reserved_pool_drain_pending(pool, 110, mock_lock, mock_point_reached, &ctx, nullptr, &rel_n, 0, ret,
                                      &ret_n, ARRAY_COUNT(ret)) == 0);
    CHECK(pool->pending_count == 1);
    CHECK(rel_n == 0 && ret_n == 0);

    // With room in out_release, it promotes and evicts kFlood's oldest ready entry cleanly.
    void* rel[RESERVED_POOL_DRAIN_MAX];
    CHECK(drain_pool(pool, &ctx, 110, rel, &rel_n, ret, &ret_n) == 1);
    CHECK(pool->pending_count == 0);
    CHECK(rel_n == 1 && rel[0] == (void*)(uintptr_t)(0xB0000 + 32u));
    CHECK(reserved_pool_pop_ready(pool, kFlood) == capped_pend);

    free(pool);

    // Edge case: pool full with RESERVED_POOL_READY_CAP distinct keys; inserting another copy of
    // the exact key currently at lru_tail evicts its old slot (freeing its KeySlot) and cleanly
    // re-links the new entry for that key.
    pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;
    ReservedTextureKey kFirst = {};
    for (u32 i = 0; i < RESERVED_POOL_READY_CAP; i++) {
        ReservedTextureKey k = {};
        CHECK(reserved_texture_key_from_desc(
            make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64 + (u64)i * 4, 64, 1, 1, DXGI_FORMAT_BC1_UNORM),
            &k));
        if (i == 0)
            kFirst = k;
        reserved_pool_insert_ready(pool, (void*)(uintptr_t)(0x20000 + i), k, &ev);
        CHECK(ev == nullptr);
    }
    void* replacement = (void*)(uintptr_t)0x90001;
    reserved_pool_insert_ready(pool, replacement, kFirst, &ev);
    CHECK(ev == (void*)(uintptr_t)0x20000);
    CHECK(pool->ready_count == RESERVED_POOL_READY_CAP);
    CHECK(reserved_pool_pop_ready(pool, kFirst) == replacement);
    CHECK(reserved_pool_pop_ready(pool, kFirst) == nullptr);
    CHECK(pool->ready_count == RESERVED_POOL_READY_CAP - 1u);

    free(pool);
}

static void test_pending_cursor_no_convoy() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    ReservedTextureKey kA = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1024, 1024, 1, 9, DXGI_FORMAT_BC1_UNORM), &kA));

    void* overflow = nullptr;
    // Fill slots 0..RESERVED_POOL_DRAIN_MAX-1 with unreached entries, then 16 reached entries behind them.
    for (u32 i = 0; i < RESERVED_POOL_DRAIN_MAX; i++) {
        reserved_pool_push_pending(pool, (void*)(uintptr_t)(0xD0000 + i), kA, make_point(9999), 1000,
                                   &overflow);
        CHECK(overflow == nullptr);
    }
    for (u32 i = 0; i < 16u; i++) {
        reserved_pool_push_pending(pool, (void*)(uintptr_t)(0xE0000 + i), kA, make_point(10), 1000,
                                   &overflow);
        CHECK(overflow == nullptr);
    }

    MockPoolCtx ctx = {10, false, 0};
    void* rel[RESERVED_POOL_DRAIN_MAX];
    void* ret[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0, ret_n = 0;

    // Round 1 inspects slots 0..DRAIN_MAX-1 (all unreached) and advances pending_cursor.
    CHECK(drain_pool(pool, &ctx, 1050, rel, &rel_n, ret, &ret_n) == 0);
    CHECK(pool->ready_count == 0);
    // Round 2 starts from pending_cursor and immediately promotes all 16 reached entries without
    // convoying behind the unreached front slots.
    CHECK(drain_pool(pool, &ctx, 1050, rel, &rel_n, ret, &ret_n) == 16u);
    CHECK(pool->ready_count == 16u);
    CHECK(pool->pending_count == RESERVED_POOL_DRAIN_MAX);
    CHECK(ctx.point_while_locked == 0);

    free(pool);

    // Aged min_retired_ms refresh: an old entry promotes early, so the next drain at the old
    // deadline sees 0 aged entries and refreshes pending_min_retired_ms; a later entry still
    // ages out right on schedule.
    pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;
    void* early = (void*)(uintptr_t)0xF001;
    void* later = (void*)(uintptr_t)0xF002;
    reserved_pool_push_pending(pool, early, kA, make_point(5), 100, &overflow);
    CHECK(overflow == nullptr);
    reserved_pool_push_pending(pool, later, kA, make_point(9999), 3000, &overflow);
    CHECK(overflow == nullptr);

    ctx.completed = 5;
    CHECK(drain_pool(pool, &ctx, 200, rel, &rel_n, ret, &ret_n) == 1u); // early promotes
    CHECK(pool->pending_count == 1u);
    // At 100 + MAX_DEFER_MS: early is gone, later is not yet aged -> refreshes min_retired_ms to 3000.
    CHECK(drain_pool(pool, &ctx, 100 + RESERVED_POOL_MAX_DEFER_MS, rel, &rel_n, ret, &ret_n) == 0u);
    CHECK(pool->pending_min_retired_ms == 3000ull);
    CHECK(pool->pending_count == 1u);
    // At 3000 + MAX_DEFER_MS: later ages out on schedule.
    CHECK(drain_pool(pool, &ctx, 3000 + RESERVED_POOL_MAX_DEFER_MS, rel, &rel_n, ret, &ret_n) == 1u);
    CHECK(ret_n == 1u && ret[0] == later);
    CHECK(pool->pending_count == 0u);
    CHECK(pool->pending_min_retired_ms == ~0ull);

    free(pool);
}

static void test_pending_acquire_behind_unrelated_batch() {
    ReservedTexturePool* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;

    ReservedTextureKey wanted = {}, other = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, 1, 8, DXGI_FORMAT_BC1_UNORM), &wanted));
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, 1, 8, DXGI_FORMAT_BC7_UNORM), &other));

    void* overflow = nullptr;
    void* aged = (void*)(uintptr_t)0x4000;
    void* blocked = (void*)(uintptr_t)0x4001;
    void* reusable = (void*)(uintptr_t)0x4002;
    constexpr u64 now = 100 + RESERVED_POOL_MAX_DEFER_MS;
    reserved_pool_push_pending(pool, aged, other, make_point(99), 100, &overflow);
    for (u32 i = 1; i < RESERVED_POOL_DRAIN_MAX; i++)
        reserved_pool_push_pending(pool, (void*)(uintptr_t)(0x5000 + i), other, make_point(99), now, &overflow);
    reserved_pool_push_pending(pool, blocked, wanted, make_point(20), now, &overflow);
    reserved_pool_push_pending(pool, reusable, wanted, make_point(10), now, &overflow);
    CHECK(overflow == nullptr);

    MockPoolCtx ctx = {10, false, 0};
    void* rel[RESERVED_POOL_DRAIN_MAX];
    void* ret[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n, ret_n;
    ReservedPoolRequest request = {wanted, nullptr};
    // Both matching entries are behind a full batch. Claim only the reached one, while
    // unrelated aged work still gets retired and no ready slot is occupied by the direct hit.
    CHECK(drain_pool(pool, &ctx, now, rel, &rel_n, ret, &ret_n, &request) == 2);
    CHECK(request.resource == reusable);
    CHECK(ret_n == 1 && ret[0] == aged);
    CHECK(rel_n == 0);
    CHECK(reserved_pool_pop_ready(pool, wanted, false) == nullptr);

    request.resource = nullptr;
    CHECK(drain_pool(pool, &ctx, now, rel, &rel_n, ret, &ret_n, &request) == 0);
    CHECK(request.resource == nullptr);

    ctx.completed = 20;
    CHECK(drain_pool(pool, &ctx, now, rel, &rel_n, ret, &ret_n, &request) == 1);
    CHECK(request.resource == blocked);
    CHECK(ctx.point_while_locked == 0);
    free(pool);
}

// Simulate overflow in the unlocked fence query. A later owner can occupy the
// same slot with the same shape, but the earlier fence cannot release it.
static void test_pending_acquire_racing_overflow() {
    auto* pool = (ReservedTexturePool*)calloc(1, sizeof(ReservedTexturePool));
    CHECK(pool != nullptr);
    if (!pool)
        return;
    ReservedTextureKey wanted = {}, other = {};
    CHECK(reserved_texture_key_from_desc(
        make_desc0(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 128, 128, 1, 1, DXGI_FORMAT_R8_UNORM), &wanted));
    other = wanted;
    other.width *= 2;
    void* first = (void*)(uintptr_t)0x4000;
    void* replacement = (void*)(uintptr_t)0x4001;
    void* overflow = nullptr;
    reserved_pool_push_pending(pool, first, wanted, make_point(1), 1, &overflow);
    for (u32 i = 1; i < RESERVED_POOL_PENDING_CAP; i++)
        reserved_pool_push_pending(pool, (void*)(uintptr_t)(0x5000 + i), other, make_point(3), 2, &overflow);
    struct Race {
        MockPoolCtx ctx;
        ReservedTexturePool* pool;
        ReservedTextureKey key;
        void* replacement;
        void* evicted;
    } race = {{1, false, 0}, pool, wanted, replacement, nullptr};
    auto query = [](const GpuRetirePoint& point, void* raw) {
        auto& r = *(Race*)raw;
        CHECK(!r.ctx.locked);
        if (!r.evicted)
            reserved_pool_push_pending(r.pool, r.replacement, r.key, make_point(2), 3, &r.evicted);
        return point.after[0] <= r.ctx.completed;
    };
    void* rel[RESERVED_POOL_DRAIN_MAX];
    void* ret[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0, ret_n = 0;
    ReservedPoolRequest request = {wanted, nullptr};
    CHECK(reserved_pool_drain_pending(pool, 3, mock_lock, query, &race, rel, &rel_n, ARRAY_COUNT(rel),
                                      ret, &ret_n, ARRAY_COUNT(ret), &request) == 0);
    CHECK(race.evicted == first && !request.resource && !rel_n && !ret_n);
    race.ctx.completed = 2;
    CHECK(drain_pool(pool, &race.ctx, 4, rel, &rel_n, ret, &ret_n, &request) == 1);
    CHECK(request.resource == replacement && !rel_n && !ret_n);
    free(pool);
}

void test_reserved_pool() {
    test_reserved_keys();
    test_pending_drain_and_defer();
    test_pending_slots_and_overflow();
    test_lifo_lru_and_overflow();
    test_per_key_cap_and_lru_tail_reinsert();
    test_pending_cursor_no_convoy();
    test_pending_acquire_behind_unrelated_batch();
    test_pending_acquire_racing_overflow();
}
