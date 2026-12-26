// View records (see view_records.h).

#include "hle/d3d12/view_records.h"

#include <malloc.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"

#define FIRST_BUCKETS 1024u

void view_records_init(ViewRecords* t) {
    memset(t, 0, sizeof(*t));
    InitializeSRWLock(&t->lock);
    t->free_head = VIEW_RECORD_NONE;
    t->pending = (long)VIEW_RECORD_NONE;
    t->epoch = 1;
}

void view_records_free(ViewRecords* t) {
    for (u32 c = 0; c < VIEW_RECORD_MAX_CHUNKS; c++)
        _aligned_free(t->chunks[c]);
    free(t->buckets);
    free(t->orphans);
    free(t->dead);
    memset(t, 0, sizeof(*t));
}

u32 view_key_hash(const ViewKey& key) {
    static_assert(sizeof(ViewKey) == 15 * sizeof(u64), "view_key_hash expects 15 u64 words");
    u64 words[15];
    memcpy(words, &key, sizeof(words));
    u64 h0 = 0x9E3779B97F4A7C15ull;
    u64 h1 = 0xBF58476D1CE4E5B9ull;
    u64 h2 = 0x94D049BB133111EBull;
    for (u32 i = 0; i < 15; i += 3) {
        h0 = (h0 ^ words[i]) * 0xBF58476D1CE4E5B9ull;
        h1 = (h1 ^ words[i + 1]) * 0x94D049BB133111EBull;
        h2 = (h2 ^ words[i + 2]) * 0x9E3779B97F4A7C15ull;
        h0 ^= h0 >> 31;
        h1 ^= h1 >> 31;
        h2 ^= h2 >> 31;
    }
    u64 h = h0 ^ h1 ^ h2;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return (u32)(h ^ (h >> 32));
}

// --- keys -------------------------------------------------------------------------------------------

void view_key_srv(const D3D12_SHADER_RESOURCE_VIEW_DESC& d, ViewKey* key) {
    static_assert(sizeof(d) <= VIEW_KEY_DESC_BYTES, "view key holds the description");
    D3D12_SHADER_RESOURCE_VIEW_DESC n;
    memset(&n, 0, sizeof(n));
    n.Format = d.Format;
    n.ViewDimension = d.ViewDimension;
    n.Shader4ComponentMapping = d.Shader4ComponentMapping;
    usize bytes = 0; // of the union member the dimension uses, all 32-bit fields
    switch (d.ViewDimension) {
    case D3D12_SRV_DIMENSION_BUFFER:
        n.Buffer.FirstElement = d.Buffer.FirstElement;
        n.Buffer.NumElements = d.Buffer.NumElements;
        n.Buffer.StructureByteStride = d.Buffer.StructureByteStride;
        n.Buffer.Flags = d.Buffer.Flags;
        break;
    case D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE:
        n.RaytracingAccelerationStructure.Location = d.RaytracingAccelerationStructure.Location;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE1D:
        bytes = sizeof(d.Texture1D);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
        bytes = sizeof(d.Texture1DArray);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2D:
        bytes = sizeof(d.Texture2D);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
        bytes = sizeof(d.Texture2DArray);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DMS:
        bytes = sizeof(d.Texture2DMS);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
        bytes = sizeof(d.Texture2DMSArray);
        break;
    case D3D12_SRV_DIMENSION_TEXTURE3D:
        bytes = sizeof(d.Texture3D);
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBE:
        bytes = sizeof(d.TextureCube);
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
        bytes = sizeof(d.TextureCubeArray);
        break;
    default:
        bytes = sizeof(d.Texture2DArray); // the largest texture member
        break;
    }
    memcpy(&n.Texture2DArray, &d.Texture2DArray, bytes);
    key->view = VIEW_KEY_SRV;
    memcpy(key->desc, &n, sizeof(n));
}

void view_key_uav(const D3D12_UNORDERED_ACCESS_VIEW_DESC& d, ViewKey* key) {
    static_assert(sizeof(d) <= VIEW_KEY_DESC_BYTES, "view key holds the description");
    D3D12_UNORDERED_ACCESS_VIEW_DESC n;
    memset(&n, 0, sizeof(n));
    n.Format = d.Format;
    n.ViewDimension = d.ViewDimension;
    usize bytes = 0;
    switch (d.ViewDimension) {
    case D3D12_UAV_DIMENSION_BUFFER:
        n.Buffer.FirstElement = d.Buffer.FirstElement;
        n.Buffer.NumElements = d.Buffer.NumElements;
        n.Buffer.StructureByteStride = d.Buffer.StructureByteStride;
        n.Buffer.CounterOffsetInBytes = d.Buffer.CounterOffsetInBytes;
        n.Buffer.Flags = d.Buffer.Flags;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE1D:
        bytes = sizeof(d.Texture1D);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE1DARRAY:
        bytes = sizeof(d.Texture1DArray);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2D:
        bytes = sizeof(d.Texture2D);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
        bytes = sizeof(d.Texture2DArray);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DMS:
        bytes = sizeof(d.Texture2DMS);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY:
        bytes = sizeof(d.Texture2DMSArray);
        break;
    case D3D12_UAV_DIMENSION_TEXTURE3D:
        bytes = sizeof(d.Texture3D);
        break;
    default:
        bytes = sizeof(d.Texture2DArray);
        break;
    }
    memcpy(&n.Texture2DArray, &d.Texture2DArray, bytes);
    key->view = VIEW_KEY_UAV;
    memcpy(key->desc, &n, sizeof(n));
}

// --- table ------------------------------------------------------------------------------------------

static u64 record_id(u32 index, u32 generation) {
    return (u64)generation << 32 | index;
}

static inline u64 pack_gen_refs(u32 generation, u32 refs) {
    return ((u64)generation << 32) | refs;
}

static bool same_key(const ViewKey& a, const ViewKey& b) {
    return memcmp(&a, &b, sizeof(ViewKey)) == 0;
}

// The live record of `key`, or VIEW_RECORD_NONE. Under the lock.
static u32 find(ViewRecords* t, const ViewKey& key, u32 hash) {
    if (!t->buckets)
        return VIEW_RECORD_NONE;
    for (u32 i = t->buckets[hash & t->bucket_mask]; i != VIEW_RECORD_NONE;) {
        ViewRecord* r = view_record_at(t, i);
        if (r->hash == hash && r->key.bits[0] == key.bits[0] && r->key.resource == key.resource &&
            same_key(r->key, key))
            return i;
        i = r->next;
    }
    return VIEW_RECORD_NONE;
}

// Under the exclusive lock. False if out of memory (the table keeps its buckets).
static bool grow_buckets(ViewRecords* t) {
    u32 count = t->buckets ? (t->bucket_mask + 1) * 2 : FIRST_BUCKETS;
    u32* buckets = (u32*)malloc((usize)count * sizeof(u32));
    if (!buckets)
        return false;
    memset(buckets, 0xFF, (usize)count * sizeof(u32));
    for (u32 i = 0; i < t->count; i++) {
        ViewRecord* r = view_record_at(t, i);
        if (r->state != VIEW_RECORD_LIVE)
            continue;
        r->next = buckets[r->hash & (count - 1)];
        buckets[r->hash & (count - 1)] = i;
    }
    free(t->buckets);
    t->buckets = buckets;
    t->bucket_mask = count - 1;
    return true;
}

// Appends `value` to a growable index list. Under the exclusive lock. False if out of memory.
static bool push_index(u32** list, u32* count, u32* capacity, u32 value) {
    if (*count == *capacity) {
        u32 grown = *capacity ? *capacity * 2 : 256;
        u32* p = (u32*)realloc(*list, (usize)grown * sizeof(u32));
        if (!p)
            return false;
        *list = p;
        *capacity = grown;
    }
    (*list)[(*count)++] = value;
    return true;
}

// A record index to make a view in, or VIEW_RECORD_NONE. Under the exclusive lock.
static u32 reserve(ViewRecords* t) {
    u32 index = t->free_head;
    if (index != VIEW_RECORD_NONE) {
        ViewRecord* r = view_record_at(t, index);
        t->free_head = r->next;
        r->state = VIEW_RECORD_RESERVED;
        r->target_id = 0;
        return index; // its generation was moved on when it died: no id handed out names it
    }
    index = t->count;
    u32 chunk = index >> VIEW_RECORD_CHUNK_SHIFT;
    if (chunk >= VIEW_RECORD_MAX_CHUNKS)
        return VIEW_RECORD_NONE;
    if (!t->chunks[chunk]) {
        ViewRecord* records = (ViewRecord*)_aligned_malloc((usize)VIEW_RECORD_CHUNK * sizeof(ViewRecord), 64);
        if (!records)
            return VIEW_RECORD_NONE;
        memset(records, 0, (usize)VIEW_RECORD_CHUNK * sizeof(ViewRecord));
        t->chunks[chunk] = records;
    }
    ViewRecord* r = view_record_at(t, index);
    r->gen_refs = (LONG64)pack_gen_refs(1, 0);
    r->state = VIEW_RECORD_RESERVED;
    r->target_id = 0;
    InterlockedIncrement((volatile long*)&t->count); // after the chunk: lock-free readers check the count
    return index;
}

// Marks the record used this epoch: written once an epoch (tables mirrored by many threads share the line).
static void touch(ViewRecords* t, ViewRecord* r) {
    u32 epoch = t->epoch;
    if (r->used != epoch)
        r->used = epoch;
}

static void unreserve_locked(ViewRecords* t, u32 index) {
    ViewRecord* r = view_record_at(t, index);
    r->state = VIEW_RECORD_FREE;
    r->next = t->free_head;
    t->free_head = index;
}

static inline void notify_ref(const ViewRecords* t, u64 keeper, s32 delta) {
    if (t->on_ref && keeper)
        t->on_ref(keeper, delta);
}

u64 view_records_acquire(ViewRecords* t, const ViewKey& key, u32 hash, u32* reserved) {
    *reserved = VIEW_RECORD_NONE;
    // Steady-state recording hits existing view records on the vast majority of calls: take the shared
    // lock first so concurrent recording workers don't serialize on shard locks during cache hits.
    AcquireSRWLockShared(&t->lock);
    u32 index = find(t, key, hash);
    if (index != VIEW_RECORD_NONE) {
        ViewRecord* r = view_record_at(t, index);
        u64 keeper = r->key.keeper;
        u64 gr = (u64)InterlockedIncrement64(&r->gen_refs);
        touch(t, r);
        u64 id = record_id(index, (u32)(gr >> 32));
        ReleaseSRWLockShared(&t->lock);
        notify_ref(t, keeper, 1);
        return id;
    }
    ReleaseSRWLockShared(&t->lock);

    AcquireSRWLockExclusive(&t->lock);
    index = find(t, key, hash);
    if (index != VIEW_RECORD_NONE) {
        ViewRecord* r = view_record_at(t, index);
        u64 keeper = r->key.keeper;
        u64 gr = (u64)InterlockedIncrement64(&r->gen_refs);
        // Taken again, it starts a fresh grace period: a title copy of the slot made just before the slot is
        // written again isn't mirrored yet.
        touch(t, r);
        u64 id = record_id(index, (u32)(gr >> 32));
        ReleaseSRWLockExclusive(&t->lock);
        notify_ref(t, keeper, 1);
        return id;
    }
    u32 seq_before = t->insert_seq;
    u32 idx = reserve(t);
    if (idx != VIEW_RECORD_NONE)
        view_record_at(t, idx)->died = seq_before;
    *reserved = idx;
    ReleaseSRWLockExclusive(&t->lock);
    return 0;
}

u64 view_records_insert(ViewRecords* t, u32 index, const ViewKey& key, u32 hash, bool* fresh) {
    AcquireSRWLockExclusive(&t->lock);
    ViewRecord* r = view_record_at(t, index);
    u32 other = (r->died != t->insert_seq) ? find(t, key, hash) : VIEW_RECORD_NONE;
    if (other != VIEW_RECORD_NONE) {
        ViewRecord* o = view_record_at(t, other);
        u64 keeper = o->key.keeper;
        u64 gr = (u64)InterlockedIncrement64(&o->gen_refs);
        touch(t, o);
        u64 id = record_id(other, (u32)(gr >> 32));
        unreserve_locked(t, index);
        ReleaseSRWLockExclusive(&t->lock);
        notify_ref(t, keeper, 1);
        *fresh = false;
        return id;
    }
    if (((t->live + 1) * 2 > (t->buckets ? t->bucket_mask + 1 : 0)) && !grow_buckets(t) && !t->buckets) {
        unreserve_locked(t, index); // no buckets at all: the record can't be found, so it can't be made
        ReleaseSRWLockExclusive(&t->lock);
        *fresh = false;
        return 0;
    }
    u32 gen = view_record_generation(r);
    r->key = key;
    r->hash = hash;
    r->used = t->epoch;
    r->listed = 0;
    r->next = t->buckets[hash & t->bucket_mask];
    t->buckets[hash & t->bucket_mask] = index;
    t->live++;
    t->insert_seq++;
    r->state = VIEW_RECORD_LIVE;
    InterlockedExchange64(&r->gen_refs, (LONG64)pack_gen_refs(gen, 1));
    u64 id = record_id(index, gen);
    ReleaseSRWLockExclusive(&t->lock);
    notify_ref(t, key.keeper, 1);
    *fresh = true;
    return id;
}

void view_records_unreserve(ViewRecords* t, u32 index) {
    AcquireSRWLockExclusive(&t->lock);
    unreserve_locked(t, index);
    ReleaseSRWLockExclusive(&t->lock);
}

// The record `id` names if it is live; nullptr if not.
static ViewRecord* named(ViewRecords* t, u64 id) {
    u32 index = view_record_index(id);
    u32 generation = (u32)(id >> 32);
    if (!generation || index >= t->count)
        return nullptr;
    ViewRecord* r = view_record_at(t, index);
    return view_record_generation(r) == generation && r->state == VIEW_RECORD_LIVE ? r : nullptr;
}

bool view_records_add_ref_n(ViewRecords* t, u64 id, u32 count) {
    if (!count)
        return true;
    u32 index = view_record_index(id);
    u32 generation = (u32)(id >> 32);
    if (!generation || index >= t->count)
        return false;
    ViewRecord* r = view_record_at(t, index);
    // Lock-free while refs > 0 and generation still matches `id`: atomic 64-bit CAS eliminates the
    // ABA race where `r` dies, is recycled, and becomes live in a new generation between checking
    // `generation` and incrementing `refs`.
    for (;;) {
        u64 cur = (u64) * (const volatile LONG64*)&r->gen_refs;
        if ((u32)(cur >> 32) != generation)
            return false;
        u32 refs = (u32)cur;
        if (refs == 0)
            break;
        u64 next = pack_gen_refs(generation, refs + count);
        if ((u64)InterlockedCompareExchange64(&r->gen_refs, (LONG64)next, (LONG64)cur) == cur) {
            touch(t, r);
            notify_ref(t, r->key.keeper, (s32)count);
            return true;
        }
    }
    // From 0 under the shared lock: ticks kill unreferenced records under the exclusive one.
    AcquireSRWLockShared(&t->lock);
    u64 keeper = 0;
    bool ok = view_record_generation(r) == generation && r->state == VIEW_RECORD_LIVE;
    if (ok) {
        keeper = r->key.keeper;
        InterlockedExchangeAdd64(&r->gen_refs, (LONG64)count);
        touch(t, r);
    }
    ReleaseSRWLockShared(&t->lock);
    if (ok)
        notify_ref(t, keeper, (s32)count);
    return ok;
}

bool view_records_add_ref(ViewRecords* t, u64 id) {
    return view_records_add_ref_n(t, id, 1);
}

void view_records_release_n(ViewRecords* t, u64 id, u32 count) {
    if (!id || !count)
        return;
    u32 index = view_record_index(id);
    u32 generation = (u32)(id >> 32);
    if (!generation || index >= t->count)
        return;
    ViewRecord* r = view_record_at(t, index);
    // Validate ownership while the caller's refs are still held, then notify before subtracting.
    // A post-CAS notify would race another thread dropping the last ref: the record could die
    // (payload dropped, keeper released) before key.keeper is dereferenced. Validation with
    // refs >= count > 0 means live with a stable key, and the notify is adjacent to it; the
    // subtraction below is the old CAS loop, with rollback of the early notify if abandoned.
    u64 valid = (u64) * (const volatile LONG64*)&r->gen_refs;
    if ((u32)(valid >> 32) != generation || count > (u32)valid) {
        LOG_E_ONCE("d3d12",
                   "view_records_release_n validation on index %u: id_gen=%u cur_gen=%u refs=%u drop=%u",
                   index, generation, (u32)(valid >> 32), (u32)valid, count);
        return;
    }
    // Only a valid release may refresh this generation. Touch before the count can read zero.
    touch(t, r);
    u64 keeper = r->key.keeper;
    notify_ref(t, keeper, -(s32)count);
    u32 prev_refs = 0;
    for (;;) {
        u64 cur = (u64) * (const volatile LONG64*)&r->gen_refs;
        u32 cur_gen = (u32)(cur >> 32);
        u32 cur_refs = (u32)cur;
        if (cur_gen != generation || cur_refs < count) {
            notify_ref(t, keeper, (s32)count); // roll back the early notify: nothing subtracted
            LOG_E_ONCE("d3d12",
                       "view_records_release_n mismatch on index %u: id_gen=%u cur_gen=%u refs=%u drop=%u",
                       index, generation, cur_gen, cur_refs, count);
            return;
        }
        u64 next = pack_gen_refs(generation, cur_refs - count);
        if ((u64)InterlockedCompareExchange64(&r->gen_refs, (LONG64)next, (LONG64)cur) == cur) {
            prev_refs = cur_refs;
            break;
        }
    }
    if (prev_refs != count)
        return;
    // Onto the pending stack, once while listed (a tick unlists records referenced again). Lock-free: titles
    // make views in the same staging slots all the time, each dropping the slot's last view.
    if (InterlockedCompareExchange(&r->listed, 1, 0) != 0)
        return;
    for (;;) {
        long head = t->pending;
        r->orphan_next = (u32)head;
        if (InterlockedCompareExchange(&t->pending, (long)index, head) == head)
            return;
    }
}

void view_records_release(ViewRecords* t, u64 id) {
    view_records_release_n(t, id, 1);
}

const ViewRecord* view_records_use(ViewRecords* t, u64 id) {
    ViewRecord* r = named(t, id);
    if (r)
        touch(t, r);
    return r;
}

// Takes the record out of its hash chain and gives it a new generation. Under the exclusive lock.
static void kill(ViewRecords* t, u32 index) {
    ViewRecord* r = view_record_at(t, index);
    u32* link = &t->buckets[r->hash & t->bucket_mask];
    while (*link != index)
        link = &view_record_at(t, *link)->next;
    *link = r->next;
    r->state = VIEW_RECORD_DEAD;
    u32 generation = view_record_generation(r) + 1;
    generation = generation ? generation : 1;
    InterlockedExchange64(&r->gen_refs, (LONG64)pack_gen_refs(generation, 0));
    r->died = t->epoch;
    t->live--;
}

static void update_dead_ready_locked(ViewRecords* t) {
    t->dead_ready_epoch =
        t->dead_head < t->dead_count ? view_record_at(t, t->dead[t->dead_head])->died : 0;
}

bool view_records_tick(ViewRecords* t, u64 now_ms) {
    if (now_ms < *(volatile u64*)&t->epoch_ms + VIEW_RECORD_EPOCH_MS)
        return false; // the common case, without the lock
    AcquireSRWLockExclusive(&t->lock);
    if (now_ms < t->epoch_ms + VIEW_RECORD_EPOCH_MS) {
        ReleaseSRWLockExclusive(&t->lock);
        return false;
    }
    t->epoch_ms = now_ms;
    u32 epoch = t->epoch + 1;
    t->epoch = epoch;
    // Records released to 0 since the last tick join the list (taken off the stack whole: no ABA). Out of
    // memory, one stays listed but off the list: alive for good, which is safe.
    u32 at = (u32)InterlockedExchange(&t->pending, (long)VIEW_RECORD_NONE);
    while (at != VIEW_RECORD_NONE) {
        u32 next = view_record_at(t, at)->orphan_next;
        push_index(&t->orphans, &t->orphan_count, &t->orphan_capacity, at);
        at = next;
    }
    // No reference can be taken from 0 meanwhile (that needs the shared lock), so a count read 0 stays 0.
    u32 kept = 0;
    for (u32 i = 0; i < t->orphan_count; i++) {
        u32 index = t->orphans[i];
        ViewRecord* r = view_record_at(t, index);
        if (view_record_refs(r) > 0) {
            // Taken again: unlisted, so its next last release lists it again. One released meanwhile found
            // it still listed and left it here: it stays (relisted) unless a release since pushed it anew.
            InterlockedExchange(&r->listed, 0);
            if (view_record_refs(r) != 0 || InterlockedCompareExchange(&r->listed, 1, 0) != 0)
                continue;
        }
        u32 age = epoch - r->used;
        if (age < VIEW_RECORD_KEEPER_GRACE_EPOCHS ||
            (age < VIEW_RECORD_GRACE_EPOCHS &&
             !(r->key.keeper && t->can_retire_early && t->can_retire_early(r->key.keeper)))) {
            t->orphans[kept++] = index;
            continue;
        }
        if (!push_index(&t->dead, &t->dead_count, &t->dead_capacity, index)) {
            t->orphans[kept++] = index; // no room to note it dead: it waits
            continue;
        }
        kill(t, index);
    }
    t->orphan_count = kept;
    update_dead_ready_locked(t);
    ReleaseSRWLockExclusive(&t->lock);
    return true;
}

u32 view_records_take_dead(ViewRecords* t, u32* out, u32 max) {
    AcquireSRWLockExclusive(&t->lock);
    u32 n = 0;
    while (n < max && t->dead_head + n < t->dead_count &&
           view_record_at(t, t->dead[t->dead_head + n])->died < t->epoch) {
        out[n] = t->dead[t->dead_head + n];
        n++;
    }
    t->dead_head += n;
    if (t->dead_head == t->dead_count) {
        t->dead_head = t->dead_count = 0;
    } else if (t->dead_head >= 1024 && t->dead_head * 2 >= t->dead_count) {
        u32 rem = t->dead_count - t->dead_head;
        memmove(t->dead, t->dead + t->dead_head, (usize)rem * sizeof(u32));
        t->dead_head = 0;
        t->dead_count = rem;
    }
    update_dead_ready_locked(t);
    ReleaseSRWLockExclusive(&t->lock);
    return n;
}

void view_records_recycle(ViewRecords* t, const u32* indices, u32 count) {
    AcquireSRWLockExclusive(&t->lock);
    for (u32 i = 0; i < count; i++)
        unreserve_locked(t, indices[i]);
    ReleaseSRWLockExclusive(&t->lock);
}
