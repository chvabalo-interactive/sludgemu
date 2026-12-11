// Tests for view records (hle/d3d12/view_records).

#include <string.h>

#include "hle/d3d12/view_records.h"
#include "test.h"

static ViewKey key_of(u32 n) {
    ViewKey k;
    memset(&k, 0, sizeof(k));
    k.type_word = 0x20000u;
    k.view = VIEW_KEY_SRV;
    k.keeper = 0x1000 + n;
    k.bits[0] = n;
    return k;
}

// A new view takes a record index to make it in; the same view again finds it (deduplicated), another
// view gets another record.
static u64 make(ViewRecords* t, const ViewKey& k) {
    u32 index = VIEW_RECORD_NONE;
    u64 id = view_records_acquire(t, k, view_key_hash(k), &index);
    if (id)
        return id;
    CHECK(index != VIEW_RECORD_NONE);
    bool fresh = false;
    id = view_records_insert(t, index, k, view_key_hash(k), &fresh);
    CHECK(fresh);
    return id;
}

static void test_dedup_and_references() {
    ViewRecords t;
    view_records_init(&t);
    ViewKey a = key_of(1), b = key_of(2);
    u64 ia = make(&t, a);
    CHECK(ia != 0 && (ia >> 32) != 0);
    u32 reserved = 0;
    u64 again = view_records_acquire(&t, a, view_key_hash(a), &reserved);
    CHECK(again == ia && reserved == VIEW_RECORD_NONE);
    u64 ib = make(&t, b);
    CHECK(ib != ia);
    const ViewRecord* r = view_records_use(&t, ia);
    CHECK(r && view_record_refs(r) == 2 && memcmp(&r->key, &a, sizeof(a)) == 0);
    CHECK(view_records_add_ref(&t, ia));
    CHECK(view_record_refs(r) == 3);
    view_records_release(&t, ia);
    view_records_release(&t, ia);
    view_records_release(&t, ia);
    // Unreferenced: on the pending stack (once), on the orphan list from the next tick.
    CHECK(view_record_refs(r) == 0 && r->listed == 1 && t.pending == (long)view_record_index(ia) &&
          t.orphan_count == 0);
    // It still serves copies, and an API copy of a slot naming it takes it back from 0.
    CHECK(view_records_use(&t, ia) == r);
    CHECK(view_records_add_ref(&t, ia) && view_record_refs(r) == 1);
    view_records_release(&t, ia);
    CHECK(view_record_refs(r) == 0 && t.pending == (long)view_record_index(ia) &&
          r->orphan_next == VIEW_RECORD_NONE);
    // Made again: the same record, off the list at the next tick.
    CHECK(make(&t, a) == ia);
    CHECK(view_records_tick(&t, 1000));
    CHECK(t.orphan_count == 0 && t.pending == (long)VIEW_RECORD_NONE && r->listed == 0);
    view_records_release(&t, ia);
    CHECK(t.pending == (long)view_record_index(ia)); // listed again
    // Cacheline alignment & coalesced multi-ref release (view_records_release_n).
    CHECK(sizeof(ViewRecord) % 64 == 0);
    CHECK(((uintptr_t)view_record_at(&t, 0) & 63) == 0 && ((uintptr_t)view_record_at(&t, 1) & 63) == 0);
    const ViewRecord* rb = view_records_use(&t, ib);
    CHECK(rb && view_record_refs(rb) == 1 && rb->listed == 0);
    CHECK(view_records_add_ref(&t, ib) && view_records_add_ref(&t, ib) && view_record_refs(rb) == 3);
    view_records_release_n(&t, ib, 2);
    CHECK(view_record_refs(rb) == 1 && rb->listed == 0);
    CHECK(view_records_add_ref(&t, ib) && view_records_add_ref(&t, ib) && view_record_refs(rb) == 3);
    view_records_release_n(&t, ib, 3);
    CHECK(view_record_refs(rb) == 0 && rb->listed == 1 && t.pending == (long)view_record_index(ib));
    view_records_release_n(&t, 0, 5);  // no record: nothing
    view_records_release_n(&t, ib, 0); // zero count: nothing
    view_records_release(&t, 0); // no record: nothing
    view_records_free(&t);
}

// An unreferenced record goes VIEW_RECORD_GRACE_EPOCHS epochs after its last use; copies using it (mirrors)
// keep it. Gone, its id finds nothing; its payload is handed over an epoch later, and its index comes back
// with a new generation.
static void test_grace_and_recycling() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));
    CHECK(!view_records_tick(&t, now + VIEW_RECORD_EPOCH_MS - 1)); // too soon
    ViewKey a = key_of(1), b = key_of(2);
    u64 ia = make(&t, a), ib = make(&t, b);
    view_records_release(&t, ia);
    view_records_release(&t, ib);
    u32 dead[8];
    // `b` is used every few epochs (a table mirrored), `a` never.
    for (u32 e = 1; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
        if (e % 4 == 0)
            CHECK(view_records_use(&t, ib) != nullptr);
    }
    // `a` unused for grace - 1 epochs: still there. These uses restart both.
    CHECK(view_records_use(&t, ia) != nullptr);
    CHECK(view_records_use(&t, ib) != nullptr);
    for (u32 e = 0; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(view_records_use(&t, ia) == nullptr);
    CHECK(view_records_use(&t, ib) == nullptr);
    CHECK(t.live == 0);
    // Both died at the last tick: handed over only after the next one.
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 0);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    u32 n = view_records_take_dead(&t, dead, ARRAY_COUNT(dead));
    CHECK(n == 2);
    CHECK(n == 2 &&
          (memcmp(&view_record_at(&t, dead[0])->key, &a, sizeof(a)) == 0 ||
           memcmp(&view_record_at(&t, dead[1])->key, &a, sizeof(a)) == 0)); // keys readable for payloads
    view_records_recycle(&t, dead, n);
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 0);
    // A new view reuses an index with another generation: old ids still find nothing.
    ViewKey c = key_of(3);
    u64 ic = make(&t, c);
    CHECK(view_record_index(ic) == view_record_index(ia) || view_record_index(ic) == view_record_index(ib));
    CHECK(ic != ia && ic != ib);
    CHECK(view_records_use(&t, ia) == nullptr && view_records_use(&t, ib) == nullptr);
    CHECK(view_records_use(&t, ic) != nullptr);
    CHECK(!view_records_add_ref(&t, ia));
    // The old view made again is a new record, not the dead one.
    u64 ia2 = make(&t, a);
    CHECK(ia2 != ia && view_records_use(&t, ia2) != nullptr);
    // Referenced records never go.
    for (u32 e = 0; e < 2 * VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(view_records_use(&t, ic) != nullptr && view_records_use(&t, ia2) != nullptr);
    view_records_free(&t);
}

// Taking a record again starts a fresh grace period: a title copy of its slot made just before the slot is
// written again (dropping the reference) is mirrored only after that.
static void test_taken_again_restarts_grace() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    ViewKey a = key_of(1);
    u64 ia = make(&t, a);
    view_records_release(&t, ia);
    for (u32 e = 1; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
    }
    // About to go at the next tick: made in a slot again, and that slot written again right away.
    const ViewRecord* r = view_record_at(&t, view_record_index(ia));
    CHECK(make(&t, a) == ia && r->used == t.epoch); // marked when taken, not only when dropped
    view_records_release(&t, ia);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    CHECK(r->state == VIEW_RECORD_LIVE && t.orphan_count == 1);
    // Same through an API copy (one tick of the grace period went above).
    for (u32 e = 2; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
    }
    CHECK(view_records_add_ref(&t, ia));
    view_records_release(&t, ia);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    CHECK(r->state == VIEW_RECORD_LIVE);
    // Left alone, it goes.
    for (u32 e = 0; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(r->state == VIEW_RECORD_DEAD && t.live == 0 && !view_records_add_ref(&t, ia));
    view_records_free(&t);
}

// Lock-free releases and ticks: a record is listed once while unreferenced and never lost from the list, in
// whatever order references come and go around ticks.
static void test_listing() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    ViewKey a = key_of(1), b = key_of(2);
    u64 ia = make(&t, a), ib = make(&t, b);
    const ViewRecord* ra = view_record_at(&t, view_record_index(ia));
    const ViewRecord* rb = view_record_at(&t, view_record_index(ib));
    view_records_release(&t, ia);
    view_records_release(&t, ib);
    // Both on the stack, newest first.
    CHECK(t.pending == (long)view_record_index(ib) && rb->orphan_next == view_record_index(ia));
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    CHECK(t.orphan_count == 2 && t.pending == (long)VIEW_RECORD_NONE);
    // `a` taken and dropped between ticks: still listed, not pushed again; the tick keeps it.
    CHECK(make(&t, a) == ia);
    view_records_release(&t, ia);
    CHECK(t.pending == (long)VIEW_RECORD_NONE);
    // `b` taken over a tick: unlisted there, pushed again by its next last release.
    CHECK(make(&t, b) == ib);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    CHECK(t.orphan_count == 1 && t.orphans[0] == view_record_index(ia) && ra->listed == 1 && rb->listed == 0);
    view_records_release(&t, ib);
    CHECK(t.pending == (long)view_record_index(ib) && rb->listed == 1);
    // Both go once unused for the grace period.
    for (u32 e = 0; e <= VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(ra->state == VIEW_RECORD_DEAD && rb->state == VIEW_RECORD_DEAD && t.live == 0 &&
          t.orphan_count == 0);
    view_records_free(&t);
}

// Two threads making the same view: the second insert finds the first's record and hands its index back.
static void test_insert_race() {
    ViewRecords t;
    view_records_init(&t);
    ViewKey a = key_of(7);
    u32 hash = view_key_hash(a);
    u32 first = VIEW_RECORD_NONE, second = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, a, hash, &first) == 0);
    CHECK(view_records_acquire(&t, a, hash, &second) == 0);
    CHECK(first != VIEW_RECORD_NONE && second != VIEW_RECORD_NONE && first != second);
    bool fresh = false;
    u64 id = view_records_insert(&t, first, a, hash, &fresh);
    CHECK(fresh && id);
    u64 other = view_records_insert(&t, second, a, hash, &fresh);
    CHECK(!fresh && other == id);
    const ViewRecord* r = view_records_use(&t, id);
    CHECK(r && view_record_refs(r) == 2 && t.live == 1);
    // The handed-back index serves the next view.
    u32 next = VIEW_RECORD_NONE;
    ViewKey b = key_of(8);
    CHECK(view_records_acquire(&t, b, view_key_hash(b), &next) == 0 && next == second);
    // An unrelated key inserted in between bumps insert_seq; `b` falls back to find() and still inserts
    // fresh.
    ViewKey c = key_of(9);
    u32 third = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, c, view_key_hash(c), &third) == 0 && third != VIEW_RECORD_NONE);
    u64 ic = view_records_insert(&t, third, c, view_key_hash(c), &fresh);
    CHECK(fresh && ic != 0);
    u64 ib = view_records_insert(&t, next, b, view_key_hash(b), &fresh);
    CHECK(fresh && ib != 0 && ib != ic && ib != id);
    CHECK(view_records_use(&t, ib) != nullptr && view_records_use(&t, ic) != nullptr);
    u32 unused = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, b, view_key_hash(b), &unused) == ib && unused == VIEW_RECORD_NONE);
    // An unreserved slot goes back to the free list and serves the next acquire.
    ViewKey d = key_of(10);
    u32 fourth = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, d, view_key_hash(d), &fourth) == 0 && fourth != VIEW_RECORD_NONE);
    view_records_unreserve(&t, fourth);
    u32 fifth = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, d, view_key_hash(d), &fifth) == 0 && fifth == fourth);
    view_records_unreserve(&t, fifth);
    // Ids that never named a record find nothing.
    CHECK(view_records_use(&t, 0) == nullptr);
    CHECK(view_records_use(&t, (u64)1 << 32 | 999999) == nullptr);
    CHECK(view_records_use(&t, (u64)7 << 32 | view_record_index(id)) == nullptr);
    view_records_free(&t);
}

// Many records: past the first chunk, through bucket growth, all found again.
static void test_many() {
    ViewRecords t;
    view_records_init(&t);
    const u32 count = VIEW_RECORD_CHUNK * 3;
    static u64 ids[VIEW_RECORD_CHUNK * 3];
    for (u32 i = 0; i < count; i++)
        ids[i] = make(&t, key_of(i));
    bool all = t.live == count;
    CHECK(t.bucket_mask + 1 >= count * 2);
    for (u32 i = 0; i < count && all; i++) {
        u32 reserved = 0;
        ViewKey k = key_of(i);
        all = view_records_acquire(&t, k, view_key_hash(k), &reserved) == ids[i] &&
              view_record_refs(view_records_use(&t, ids[i])) == 2;
    }
    CHECK(all);
    view_records_free(&t);
}

// Descriptions differing only in bytes their view doesn't use (padding, other union members) make the
// same key; any field the view uses tells keys apart.
static bool same_srv_key(const D3D12_SHADER_RESOURCE_VIEW_DESC& a, const D3D12_SHADER_RESOURCE_VIEW_DESC& b) {
    ViewKey ka, kb;
    memset(&ka, 0, sizeof(ka));
    memset(&kb, 0, sizeof(kb));
    view_key_srv(a, &ka);
    view_key_srv(b, &kb);
    return ka.view == VIEW_KEY_SRV && memcmp(&ka, &kb, sizeof(ka)) == 0 &&
           view_key_hash(ka) == view_key_hash(kb);
}

static bool same_uav_key(const D3D12_UNORDERED_ACCESS_VIEW_DESC& a,
                         const D3D12_UNORDERED_ACCESS_VIEW_DESC& b) {
    ViewKey ka, kb;
    memset(&ka, 0, sizeof(ka));
    memset(&kb, 0, sizeof(kb));
    view_key_uav(a, &ka);
    view_key_uav(b, &kb);
    return ka.view == VIEW_KEY_UAV && memcmp(&ka, &kb, sizeof(ka)) == 0;
}

static void test_key_descriptions() {
    D3D12_SHADER_RESOURCE_VIEW_DESC a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0xCD, sizeof(b));
    a.Format = b.Format = DXGI_FORMAT_BC7_UNORM;
    a.ViewDimension = b.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    a.Shader4ComponentMapping = b.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    a.Texture2D.MostDetailedMip = b.Texture2D.MostDetailedMip = 1;
    a.Texture2D.MipLevels = b.Texture2D.MipLevels = 3;
    a.Texture2D.PlaneSlice = b.Texture2D.PlaneSlice = 0;
    a.Texture2D.ResourceMinLODClamp = b.Texture2D.ResourceMinLODClamp = 0.5f;
    CHECK(same_srv_key(a, b));
    b.Texture2D.MipLevels = 4;
    CHECK(!same_srv_key(a, b));
    b.Texture2D.MipLevels = 3;
    b.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(0, 0, 0, 1);
    CHECK(!same_srv_key(a, b));
    b.Shader4ComponentMapping = a.Shader4ComponentMapping;
    b.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY; // same leading bytes, another view
    CHECK(!same_srv_key(a, b));

    // Arrays use their whole member; buffers their fields, not the padding after them.
    memset(&a, 0, sizeof(a));
    memset(&b, 0x5A, sizeof(b));
    a.Format = b.Format = DXGI_FORMAT_R32_TYPELESS;
    a.ViewDimension = b.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    a.Shader4ComponentMapping = b.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    a.Buffer.FirstElement = b.Buffer.FirstElement = 16;
    a.Buffer.NumElements = b.Buffer.NumElements = 64;
    a.Buffer.StructureByteStride = b.Buffer.StructureByteStride = 0;
    a.Buffer.Flags = b.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    CHECK(same_srv_key(a, b));
    b.Buffer.FirstElement = 17;
    CHECK(!same_srv_key(a, b));

    D3D12_UNORDERED_ACCESS_VIEW_DESC u, v;
    memset(&u, 0, sizeof(u));
    memset(&v, 0x77, sizeof(v));
    u.Format = v.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    u.ViewDimension = v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    u.Texture2DArray.MipSlice = v.Texture2DArray.MipSlice = 2;
    u.Texture2DArray.FirstArraySlice = v.Texture2DArray.FirstArraySlice = 1;
    u.Texture2DArray.ArraySize = v.Texture2DArray.ArraySize = 5;
    u.Texture2DArray.PlaneSlice = v.Texture2DArray.PlaneSlice = 0;
    CHECK(same_uav_key(u, v));
    v.Texture2DArray.FirstArraySlice = 2; // the slice range: views of one texture that differ only there
    CHECK(!same_uav_key(u, v));
}

static void test_add_ref_n() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));

    ViewKey a = key_of(101);
    u64 id = make(&t, a);
    const ViewRecord* r = view_records_use(&t, id);
    CHECK(r && view_record_refs(r) == 1);

    // Zero count is a no-op returning true.
    CHECK(view_records_add_ref_n(&t, id, 0) && view_record_refs(r) == 1);

    // Multi-ref add on live record (lock-free path), then full release via release_n.
    CHECK(view_records_add_ref_n(&t, id, 5) && view_record_refs(r) == 6);
    view_records_release_n(&t, id, 6);
    CHECK(view_record_refs(r) == 0 && r->listed == 1);

    // Resurrection from refs == 0 during grace period via add_ref_n.
    for (u32 e = 1; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
    }
    CHECK(view_records_add_ref_n(&t, id, 3) && view_record_refs(r) == 3);

    // Stays alive past grace epochs while referenced.
    for (u32 e = 0; e <= VIEW_RECORD_GRACE_EPOCHS + 2; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
    }
    CHECK(view_records_use(&t, id) == r && view_record_refs(r) == 3);

    // Release all 3 refs and let grace period expire -> record dies.
    view_records_release_n(&t, id, 3);
    CHECK(view_record_refs(r) == 0);
    for (u32 e = 0; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
    }
    CHECK(view_records_use(&t, id) == nullptr);
    CHECK(!view_records_add_ref_n(&t, id, 2));
    CHECK(!view_records_add_ref_n(&t, 0, 2));

    view_records_free(&t);
}

static void test_generation_aba_and_release_guard() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));

    ViewKey a = key_of(201), b = key_of(202);
    u64 ia = make(&t, a);
    CHECK(view_record_index(ia) == 0 && (ia >> 32) == 1);
    view_records_release(&t, ia);
    for (u32 e = 0; e <= VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    now += VIEW_RECORD_EPOCH_MS;
    view_records_tick(&t, now);
    u32 dead[4];
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 1 && dead[0] == 0);
    view_records_recycle(&t, dead, 1);

    u64 ib = make(&t, b);
    CHECK(view_record_index(ib) == 0 && (ib >> 32) == 2);
    const ViewRecord* rb = view_records_use(&t, ib);
    CHECK(rb && view_record_refs(rb) == 1 && view_record_generation(rb) == 2);

    // Stale generation add_ref / add_ref_n / release / release_n must not touch the recycled record.
    CHECK(!view_records_add_ref(&t, ia));
    CHECK(view_record_refs(rb) == 1);
    CHECK(!view_records_add_ref_n(&t, ia, 3));
    CHECK(view_record_refs(rb) == 1);
    view_records_release(&t, ia);
    view_records_release_n(&t, ia, 2);
    CHECK(view_record_refs(rb) == 1 && rb->listed == 0);

    // Over-release on live record is rejected without underflowing refs.
    view_records_release_n(&t, ib, 5);
    CHECK(view_record_refs(rb) == 1 && rb->listed == 0);

    // Normal release still transitions to 0 and lists the record.
    view_records_release(&t, ib);
    CHECK(view_record_refs(rb) == 0 && rb->listed == 1);

    view_records_free(&t);
}

static void test_kill_keepers() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));
    ViewKey a = key_of(1), b = key_of(2);
    u64 ia = make(&t, a), ib = make(&t, b);
    view_records_release(&t, ia); // unreferenced and pending-listed: the orphan path must not kill it twice
    u64 keepers[1] = {a.keeper};
    CHECK(view_records_kill_keepers(&t, keepers, 1) == 1);
    CHECK(view_records_use(&t, ia) == nullptr);
    CHECK(view_records_use(&t, ib) != nullptr);
    CHECK(view_records_kill_keepers(&t, keepers, 1) == 0);
    for (u32 e = 0; e != VIEW_RECORD_GRACE_EPOCHS + 2; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    u32 dead[8];
    u32 n = view_records_take_dead(&t, dead, ARRAY_COUNT(dead));
    CHECK(n == 1 && view_record_index(dead[0]) == view_record_index(ia));
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 0);
    view_records_recycle(&t, dead, n);
    u64 keepers_b[1] = {b.keeper};
    CHECK(view_records_kill_keepers(&t, keepers_b, 1) == 1); // referenced records die too when forced
    CHECK(view_records_use(&t, ib) == nullptr);
    view_records_free(&t);
}

void test_view_records() {
    test_key_descriptions();
    test_kill_keepers();
    test_dedup_and_references();
    test_add_ref_n();
    test_generation_aba_and_release_guard();
    test_grace_and_recycling();
    test_taken_again_restarts_grace();
    test_listing();
    test_insert_race();
    test_many();
}
