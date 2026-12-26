// Tests for view records (hle/d3d12/view_records).

#include <stdlib.h>
#include <string.h>

#include "hle/d3d12/descriptor_mirror_cache.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "hle/d3d12/texture_sync.h"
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

// An unreferenced record goes VIEW_RECORD_GRACE_EPOCHS epochs after its last use; copies using it
// (mirrors) keep it. Gone, its id finds nothing; its payload is handed over an epoch later, and its index
// comes back with a new generation.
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
        if (e % 2 == 0)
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

// Only a keeper explicitly cleared by its owner may expire early. The title can still
// mirror a placed view or copy it through the API after the shorter window.
static void test_keeper_ownership() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));
    ViewKey a = key_of(1), b = key_of(2);
    ViewKey placed = key_of(3);
    b.keeper = 0;
    t.can_retire_early = [](u64 keeper) { return keeper == key_of(1).keeper; };
    u64 ia = make(&t, a), ib = make(&t, b), ip = make(&t, placed);
    view_records_release(&t, ia);
    view_records_release(&t, ib);
    view_records_release(&t, ip);
    // A delayed sweep with an older timestamp must not advance the clock by unsigned underflow.
    CHECK(!view_records_tick(&t, now - 1));
    for (u32 e = 1; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        CHECK(view_records_tick(&t, now));
        // Worst case: release immediately before tick 1.
        CHECK(t.live == ((e - 1) * VIEW_RECORD_EPOCH_MS < 1000 ? 3u : 2u));
    }
    CHECK(view_records_use(&t, ia) == nullptr && view_records_use(&t, ib) != nullptr);
    CHECK(view_records_add_ref(&t, ip));
    const ViewRecord* r = view_records_use(&t, ip);
    CHECK(r && r->key.keeper == placed.keeper);
    view_records_release(&t, ip);
    for (u32 e = 0; e < VIEW_RECORD_GRACE_EPOCHS; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(t.live == 0);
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

static void test_target_id_reset_on_reuse() {
    ViewRecords t;
    view_records_init(&t);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));
    ViewKey a = key_of(1);
    u32 index = VIEW_RECORD_NONE;
    CHECK(view_records_acquire(&t, a, view_key_hash(a), &index) == 0);
    CHECK(index != VIEW_RECORD_NONE);
    // Sentinel on the reserved record, before insert publishes it (as record construction does).
    view_record_at(&t, index)->target_id = 12345;
    bool fresh = false;
    u64 ia = view_records_insert(&t, index, a, view_key_hash(a), &fresh);
    CHECK(fresh && ia != 0);
    const ViewRecord* r = view_records_use(&t, ia);
    CHECK(r && r->target_id == 12345);
    view_records_release(&t, ia);
    for (u32 e = 0; e != VIEW_RECORD_GRACE_EPOCHS + 6; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(view_records_use(&t, ia) == nullptr);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    u32 dead[4];
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 1);
    view_records_recycle(&t, dead, 1);
    // The freed index handed to a new view starts with no target id, whatever the dead record left
    // in it: a shown view of the new record must be checked again on its own.
    u64 ib = make(&t, key_of(2));
    CHECK(view_record_index(ib) == index);
    CHECK(view_record_at(&t, index)->target_id == 0);
    view_records_free(&t);
}

static struct {
    u64 keeper;
    s32 total;
    u32 calls;
    u32 wakes;
} g_ref_cb_state;

static void test_ref_cb(u64 keeper, s32 delta) {
    if (keeper == g_ref_cb_state.keeper) {
        s32 prev = g_ref_cb_state.total;
        g_ref_cb_state.total += delta;
        g_ref_cb_state.calls++;
        if (delta > 0 && prev <= 0 && prev + delta > 0)
            g_ref_cb_state.wakes++;
    }
}

static void test_on_ref_callback() {
    ViewRecords t;
    view_records_init(&t);
    t.on_ref = test_ref_cb;

    ViewKey a = key_of(301), b = key_of(302), zero_k = key_of(303);
    b.keeper = a.keeper; // two distinct views sharing one keeper resource
    zero_k.keeper = 0;   // null keeper must not fire callback

    g_ref_cb_state = {a.keeper, 0, 0, 0};

    // Fresh insert -> +1 (wake #1), acquire dedup -> +1, second view on same keeper -> +1.
    u64 ia = make(&t, a);
    CHECK(g_ref_cb_state.total == 1 && g_ref_cb_state.wakes == 1);
    u32 res = 0;
    CHECK(view_records_acquire(&t, a, view_key_hash(a), &res) == ia);
    CHECK(g_ref_cb_state.total == 2 && g_ref_cb_state.wakes == 1);
    u64 ib = make(&t, b);
    CHECK(ib != ia && g_ref_cb_state.total == 3 && g_ref_cb_state.wakes == 1);

    // Insert race dedup (two threads reserving for the same key) -> +1 on the winning record.
    u32 r1 = 0, r2 = 0;
    ViewKey c = key_of(304);
    c.keeper = a.keeper;
    CHECK(view_records_acquire(&t, c, view_key_hash(c), &r1) == 0 && r1 != VIEW_RECORD_NONE);
    CHECK(view_records_acquire(&t, c, view_key_hash(c), &r2) == 0 && r2 != VIEW_RECORD_NONE);
    bool fresh1 = false, fresh2 = false;
    u64 ic1 = view_records_insert(&t, r1, c, view_key_hash(c), &fresh1);
    u64 ic2 = view_records_insert(&t, r2, c, view_key_hash(c), &fresh2);
    CHECK(fresh1 && !fresh2 && ic1 == ic2 && g_ref_cb_state.total == 5);

    // Null keeper produces zero callback calls.
    u32 before_zero = g_ref_cb_state.calls;
    u64 iz = make(&t, zero_k);
    view_records_release(&t, iz);
    CHECK(g_ref_cb_state.calls == before_zero);

    // Batched add_ref_n & release_n drop total cleanly to 0 across all records sharing the keeper.
    CHECK(view_records_add_ref_n(&t, ia, 3));
    CHECK(g_ref_cb_state.total == 8);
    view_records_release_n(&t, ia, 5);
    CHECK(g_ref_cb_state.total == 3);
    view_records_release(&t, ib);
    view_records_release_n(&t, ic1, 2);
    CHECK(g_ref_cb_state.total == 0);

    // Rejected over-release must not decrement callback total.
    view_records_release(&t, ia);
    CHECK(g_ref_cb_state.total == 0);

    // Resurrection from 0 via add_ref_n fires wake #2.
    CHECK(view_records_add_ref_n(&t, ib, 2));
    CHECK(g_ref_cb_state.total == 2 && g_ref_cb_state.wakes == 2);
    view_records_release_n(&t, ib, 2);
    CHECK(g_ref_cb_state.total == 0);

    // Resurrection from 0 via acquire fires wake #3.
    CHECK(view_records_acquire(&t, a, view_key_hash(a), &res) == ia);
    CHECK(g_ref_cb_state.total == 1 && g_ref_cb_state.wakes == 3);
    view_records_release(&t, ia);
    CHECK(g_ref_cb_state.total == 0);

    view_records_free(&t);
}

static void test_on_ref_dead_generation_recycle() {
    ViewRecords t;
    view_records_init(&t);
    t.on_ref = test_ref_cb;
    ViewKey a = key_of(401), b = key_of(402);
    u64 keeper_b = b.keeper;
    g_ref_cb_state = {a.keeper, 0, 0, 0};
    u64 ia = make(&t, a);
    CHECK(g_ref_cb_state.total == 1);
    view_records_release(&t, ia);
    CHECK(g_ref_cb_state.total == 0);
    u64 now = 1000;
    CHECK(view_records_tick(&t, now));
    for (u32 e = 0; e != VIEW_RECORD_GRACE_EPOCHS + 6; e++) {
        now += VIEW_RECORD_EPOCH_MS;
        view_records_tick(&t, now);
    }
    CHECK(view_records_use(&t, ia) == nullptr);
    now += VIEW_RECORD_EPOCH_MS;
    CHECK(view_records_tick(&t, now));
    u32 dead[4];
    CHECK(view_records_take_dead(&t, dead, ARRAY_COUNT(dead)) == 1);
    view_records_recycle(&t, dead, 1);
    // Stale id: add_ref and release must not notify either keeper (validate before notify).
    u32 calls = g_ref_cb_state.calls;
    CHECK(!view_records_add_ref_n(&t, ia, 1));
    view_records_release_n(&t, ia, 1);
    CHECK(g_ref_cb_state.calls == calls && g_ref_cb_state.total == 0);
    // The recycled index under a new keeper notifies only that keeper.
    g_ref_cb_state = {keeper_b, 0, 0, 0};
    u64 ib = make(&t, b);
    CHECK(view_record_index(ib) == view_record_index(ia));
    CHECK(g_ref_cb_state.total == 1 && g_ref_cb_state.wakes == 1);
    // Over-release of the live record is rejected by validation before any notify.
    view_records_release_n(&t, ib, 5);
    CHECK(g_ref_cb_state.total == 1 && g_ref_cb_state.calls == 1);
    view_records_free(&t);
}

struct WakeProbe {
    int id;
    bool wake_new;
};

// The production collection gate, replicated: unique new wakes in inbox order (the
// wake_urgent transition gates duplicates), then the actual texture_sync_wake_compact helper.
static void test_wake_compact() {
    auto compact = [](WakeProbe** list, u32 n, WakeProbe** prefix, u32 marked) {
        texture_sync_wake_compact(list, n, marked,
                                  [&](u32 i) { return prefix[i]; },
                                  [](WakeProbe* p) {
                                      bool was = p->wake_new;
                                      p->wake_new = false;
                                      return was;
                                  });
    };
    auto check_ids = [](WakeProbe** list, u32 n, const int* expect) {
        for (u32 i = n; i-- > 0;)
            CHECK(list[i]->id == expect[i]);
    };

    // Zero marked: unchanged (no-progress pass).
    {
        WakeProbe probes[5] = {{0, false}, {1, false}, {2, false}, {3, false}, {4, false}};
        WakeProbe* list[5] = {&probes[0], &probes[1], &probes[2], &probes[3], &probes[4]};
        compact(list, 5, list, 0);
        const int expect[5] = {0, 1, 2, 3, 4};
        check_ids(list, 5, expect);
    }
    // Duplicates in the inbox: gate collects [5, 2] once each, inbox order wins.
    {
        WakeProbe probes[6] = {{0, false}, {1, false}, {2, true}, {3, false}, {4, false}, {5, true}};
        WakeProbe* list[6] = {&probes[0], &probes[5], &probes[1], &probes[2], &probes[4], &probes[3]};
        WakeProbe* prefix[2] = {&probes[5], &probes[2]};
        compact(list, 6, prefix, 2);
        const int expect[6] = {5, 2, 0, 1, 4, 3};
        check_ids(list, 6, expect);
        for (u32 i = 6; i-- > 0;)
            CHECK(!probes[i].wake_new);
    }
    // Non-new entries keep relative order behind the new batch (earlier urgents included).
    {
        WakeProbe probes[6] = {{0, false}, {1, true}, {2, false}, {3, true}, {4, false}, {5, false}};
        WakeProbe* list[6] = {&probes[5], &probes[0], &probes[3], &probes[4], &probes[1], &probes[2]};
        WakeProbe* prefix[2] = {&probes[3], &probes[1]};
        compact(list, 6, prefix, 2);
        const int expect[6] = {3, 1, 5, 0, 4, 2};
        check_ids(list, 6, expect);
    }
    // All new: front segment is exactly the prefix (inbox) order.
    {
        WakeProbe probes[4] = {{0, true}, {1, true}, {2, true}, {3, true}};
        WakeProbe* list[4] = {&probes[3], &probes[2], &probes[1], &probes[0]};
        WakeProbe* prefix[4] = {&probes[0], &probes[1], &probes[2], &probes[3]};
        compact(list, 4, prefix, 4);
        const int expect[4] = {0, 1, 2, 3};
        check_ids(list, 4, expect);
    }
    // Mixed >256 wakes: 500 new of 1000, exactly once each, odds (inbox order) then evens.
    {
        static WakeProbe probes[1000];
        static WakeProbe* list[1000];
        static WakeProbe* prefix[500];
        for (u32 i = 1000; i-- > 0;) {
            probes[i].id = (int)i;
            probes[i].wake_new = (i % 2) == 1;
            list[i] = &probes[i];
        }
        u32 slot = 500;
        for (u32 i = 1000; i-- > 0;)
            if (i % 2)
                prefix[--slot] = &probes[i];
        compact(list, 1000, prefix, 500);
        u32 idx = 0;
        for (u32 i = 0; i < 500; i++, idx++)
            CHECK(list[idx]->id == (int)(2 * i + 1));
        for (u32 i = 0; i < 500; i++, idx++)
            CHECK(list[idx]->id == (int)(2 * i));
        static bool seen[1000];
        for (u32 i = 1000; i-- > 0;) {
            CHECK(!seen[list[i]->id]);
            seen[list[i]->id] = true;
            CHECK(!list[i]->wake_new);
        }
    }
}

static void test_shadow_record_fast_builders() {
    auto check_eq = [](const u32 a[SHADER_SHADOW_RECORD_BYTES / 4],
                       const u32 b[SHADER_SHADOW_RECORD_BYTES / 4]) {
        CHECK(memcmp(a, b, SHADER_SHADOW_RECORD_BYTES) == 0);
    };

    // 1. Native CBV (aligned, biased, and zero-record) with non-zero title tail bytes.
    {
        const u64 addrs[3] = {0x1234567800ull, 0x123456780Cull, 0ull};
        const u32 recs[3] = {16u, 64u, 0u};
        for (u32 i = 0; i < 3; i++) {
            u8 slot[32];
            u64 q[4] = {
                (addrs[i] & NATIVE_CBV_ADDRESS_MASK) | (NATIVE_CBV_STRIDE_BITS << 48),
                (u64)recs[i] | (NATIVE_CBV_FORMAT_BITS << 32),
                0x1122334455667788ull ^ i,
                0x99AABBCCDDEEFF00ull + i,
            };
            memcpy(slot, q, sizeof(slot));
            u32 expect[SHADER_SHADOW_RECORD_BYTES / 4];
            u32 got[SHADER_SHADOW_RECORD_BYTES / 4];
            shadow_record(slot, nullptr, expect);
            shadow_record_cbv(slot, got);
            check_eq(got, expect);
        }
    }

    // 2. Native buffer views (SRV, SRV_WIN, UAV; viewed and zero_records fallback).
    {
        const u32 kinds[3] = {NATIVE_BUF_KIND_SRV, NATIVE_BUF_KIND_SRV_WIN, NATIVE_BUF_KIND_UAV};
        for (u32 ki = 0; ki < 3; ki++) {
            u32 kind = kinds[ki];
            u64 q0 = (0x2468ACE004ull + (u64)ki * 4) | ((u64)(ki == 0 ? 0 : 16) << 48);
            u32 recs = 256u + ki;
            u64 q1 = (u64)recs | ((u64)native_buffer_make_tag(q0, recs, kind) << 32);
            u8 slot[32];
            u64 q[4] = {q0, q1, 0xCAFEBABE01020304ull, 0xDEADBEEF05060708ull};
            memcpy(slot, q, sizeof(slot));

            u32 expect[SHADER_SHADOW_RECORD_BYTES / 4];
            u32 got[SHADER_SHADOW_RECORD_BYTES / 4];
            shadow_record(slot, nullptr, expect);
            shadow_record_native_buf(slot, kind, false, got);
            check_eq(got, expect);

            u8 zero_slot[32];
            memcpy(zero_slot, slot, sizeof(zero_slot));
            u64 zero_q1 = (u64)native_buffer_make_tag(q0, 0, kind) << 32;
            memcpy(zero_slot + 8, &zero_q1, sizeof(zero_q1));
            shadow_record(zero_slot, nullptr, expect);
            shadow_record_native_buf(slot, kind, true, got);
            check_eq(got, expect);
        }
    }

    // 3. View record slots (image SRV/UAV, raw buffer SRV/UAV, typed R32 UAV; live and null).
    {
        const u32 type_words[] = {
            (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | ((u32)SHADOW_VIEW_SRV << 8) |
                DESCRIPTOR_MARKER_IMAGE | DESCRIPTOR_MARKER_RECORD |
                ((u32)SHADOW_ELEMENT_FLOAT << DESCRIPTOR_MARKER_ELEMENT_SHIFT),
            (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | ((u32)SHADOW_VIEW_UAV << 8) |
                DESCRIPTOR_MARKER_IMAGE | DESCRIPTOR_MARKER_RECORD |
                ((u32)SHADOW_ELEMENT_UINT << DESCRIPTOR_MARKER_ELEMENT_SHIFT),
            (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | ((u32)SHADOW_VIEW_UAV << 8) |
                DESCRIPTOR_MARKER_RECORD | DESCRIPTOR_MARKER_RAW_VIEW | DESCRIPTOR_MARKER_READ_ONLY |
                ((u32)SHADOW_ELEMENT_FLOAT << DESCRIPTOR_MARKER_ELEMENT_SHIFT),
            (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | ((u32)SHADOW_VIEW_UAV << 8) |
                DESCRIPTOR_MARKER_RECORD | DESCRIPTOR_MARKER_BUFFER_R32 |
                ((u32)SHADOW_ELEMENT_SINT << DESCRIPTOR_MARKER_ELEMENT_SHIFT),
        };
        const u32 view_bits[8] = {0x1234567Cu, 0x00100001u, 0x00000400u, 0x0002403Cu,
                                  0x55667788u, 0x99AABBCCu, 0xDDEEFF00u, 0x13579BDFu};
        for (u32 i = 0; i < ARRAY_COUNT(type_words); i++) {
            u8 slot[32];
            u32 hdr[4] = {DESCRIPTOR_MARKER_MAGIC, type_words[i], 0x100u + i, 0x1u};
            memcpy(slot, hdr, 16);
            u64 tail[2] = {0xA0A1A2A3A4A5A6A7ull, 0xB0B1B2B3B4B5B6B7ull};
            memcpy(slot + 16, tail, 16);

            u32 expect[SHADER_SHADOW_RECORD_BYTES / 4];
            u32 got[SHADER_SHADOW_RECORD_BYTES / 4];
            shadow_record(slot, view_bits, expect);
            shadow_record_view(slot, type_words[i], view_bits, got);
            check_eq(got, expect);

            shadow_record(slot, nullptr, expect);
            shadow_record_view(slot, type_words[i], nullptr, got);
            check_eq(got, expect);
        }
    }

    // 4. Data and zero slots.
    {
        u8 zero[32] = {};
        u8 data[32];
        for (u32 i = 0; i < 32; i++)
            data[i] = (u8)(0x31u + i * 7u);
        u32 expect[SHADER_SHADOW_RECORD_BYTES / 4];
        u32 got[SHADER_SHADOW_RECORD_BYTES / 4];
        shadow_record(zero, nullptr, expect);
        shadow_record_data(zero, got);
        check_eq(got, expect);
        shadow_record(data, nullptr, expect);
        shadow_record_data(data, got);
        check_eq(got, expect);
    }
}

static void test_native_uav_tag_cache() {
    NativeUavTagCache c = {};
    c.entries = (NativeUavTagEntry*)calloc(NATIVE_UAV_CACHE_SLOTS, sizeof(NativeUavTagEntry));
    CHECK(c.entries != nullptr);
    c.batch_epoch = 1;

    // Find 5 distinct keys that map to the exact same 4-way set.
    const u64 seg = 0x100000000ull;
    u32 target_set = native_uav_cache_set(seg, 0, 64);
    u64 keys[5] = {0};
    u32 found = 1;
    for (u64 fe = 1; found < 5; fe++) {
        if (native_uav_cache_set(seg, fe, 64) == target_set)
            keys[found++] = fe;
    }

    // First 4 distinct keys in the same set fill all 4 ways and become pinned at batch_epoch=1.
    u32 slots[4];
    for (u32 i = 0; i < 4; i++) {
        u32 s = ~0u;
        CHECK(native_uav_tag_lookup(&c, seg, keys[i], 64, &s) == NATIVE_UAV_MISS);
        CHECK(s / NATIVE_UAV_CACHE_WAYS == target_set);
        slots[i] = s;
    }
    // Repeat lookup hits the exact same slot.
    u32 hit_slot = ~0u;
    CHECK(native_uav_tag_lookup(&c, seg, keys[1], 64, &hit_slot) == NATIVE_UAV_HIT);
    CHECK(hit_slot == slots[1]);

    // 5th distinct key in the same set while all 4 ways are pinned at batch_epoch=1 requires flush.
    u32 s5 = ~0u;
    CHECK(native_uav_tag_lookup(&c, seg, keys[4], 64, &s5) == NATIVE_UAV_NEED_FLUSH);

    // Advancing batch_epoch (simulating flush_copy_batch) unpins all 4 ways; LRU way (keys[0], since
    // keys[1] was refreshed after keys[0..3]) must be evicted.
    c.batch_epoch++;
    // Touch keys[2] and keys[3] at epoch 2 so keys[0] is definitely oldest LRU among unpinned ways.
    u32 dummy = 0;
    CHECK(native_uav_tag_lookup(&c, seg, keys[2], 64, &dummy) == NATIVE_UAV_HIT);
    CHECK(native_uav_tag_lookup(&c, seg, keys[3], 64, &dummy) == NATIVE_UAV_HIT);
    CHECK(native_uav_tag_lookup(&c, seg, keys[4], 64, &s5) == NATIVE_UAV_MISS);
    CHECK(s5 == slots[0]);
    CHECK(native_uav_tag_lookup(&c, seg, keys[4], 64, &dummy) == NATIVE_UAV_HIT && dummy == slots[0]);

    free(c.entries);
}

static void test_desc_pt_pin_batch() {
    DescPtPinBatch* b = (DescPtPinBatch*)calloc(1, sizeof(DescPtPinBatch));
    CHECK(b != nullptr);
    desc_pt_pin_init(b);

    u64 unpinned_total = 0;
    auto unpin = [&](u64, u64, u32 n) { unpinned_total += n; };

    // Bulk count rules: 1 page -> 16, 2..16 pages -> 8, >16 pages -> 0.
    CHECK(desc_pt_pin_bulk_count(PT_PAGE_SIZE) == DESC_PT_PIN_BULK_1P);
    CHECK(desc_pt_pin_bulk_count(4 * PT_PAGE_SIZE) == DESC_PT_PIN_BULK_MP);
    CHECK(desc_pt_pin_bulk_count(DESC_PT_PIN_BULK_MAX_PAGES * PT_PAGE_SIZE) == DESC_PT_PIN_BULK_MP);
    CHECK(desc_pt_pin_bulk_count((DESC_PT_PIN_BULK_MAX_PAGES + 1) * PT_PAGE_SIZE) == 0);

    // Multi-page span (4 pages) tracked on 1st hit, bulk-credited on 2nd hit, consumed via take_credit.
    u64 mp_base = 0x10000000ull;
    u64 mp_bytes = 4 * PT_PAGE_SIZE;
    desc_pt_pin_note_acquired(b, mp_base, mp_bytes, 0, unpin);
    u32 idx = desc_pt_pin_find(b, mp_base, mp_bytes);
    CHECK(idx < DESC_PT_PIN_SLOTS && b->entries[idx].credits == 0);
    desc_pt_pin_note_acquired(b, mp_base, mp_bytes, DESC_PT_PIN_BULK_MP - 1u, unpin);
    CHECK(b->entries[idx].credits == DESC_PT_PIN_BULK_MP - 1u);
    CHECK(desc_pt_pin_take_credit(b, idx));
    CHECK(b->entries[idx].credits == DESC_PT_PIN_BULK_MP - 2u);

    // Release transfers credit and exercises > 512 distinct spans (eviction + flush accounting).
    u64 expected_unpins = DESC_PT_PIN_BULK_MP - 2u;
    for (u32 i = 0; i < DESC_PT_PIN_SLOTS + 64u; i++) {
        u64 pbase = 0x20000000ull + (u64)i * PT_PAGE_SIZE;
        desc_pt_pin_release(b, pbase, PT_PAGE_SIZE, unpin);
        expected_unpins += 1;
    }
    CHECK(unpinned_total > 0);
    desc_pt_pin_flush(b, unpin);
    CHECK(unpinned_total == expected_unpins);
    CHECK(b->count == 0 && !b->hash_ready);

    free(b);
}

void test_view_records() {
    test_key_descriptions();
    test_shadow_record_fast_builders();
    test_native_uav_tag_cache();
    test_desc_pt_pin_batch();
    test_dedup_and_references();
    test_add_ref_n();
    test_generation_aba_and_release_guard();
    test_on_ref_callback();
    test_on_ref_dead_generation_recycle();
    test_wake_compact();
    test_grace_and_recycling();
    test_keeper_ownership();
    test_taken_again_restarts_grace();
    test_listing();
    test_insert_race();
    test_target_id_reset_on_reuse();
    test_many();
}
