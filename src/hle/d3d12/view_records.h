#pragma once

#include <stddef.h>
#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// View records: the views copies of console descriptor slots name.
//
// Titles build descriptor tables by copying descriptor memory themselves, and a copy keeps the view the
// source slot held when copied, whatever the title makes in that slot later (titles make views in staging
// slots, copy them into tables and make the next views in the same slots). A view whose console slot can't
// hold all it is (image views: the desktop view, the texture behind it and half of the console descriptor;
// samplers) is made once into a record that never changes while it lives: the slot's marker names the
// record, so every copy of the slot names it too.
//
// Records are deduplicated by their key, which describes the view whole: making the same view again (in
// the same slot each frame, or in many slots) takes the same record. The slots holding a record through
// the API (where it was made, API copies) count references. Title copies can't be counted: a record no
// slot references any more lives on while copies are mirrored (each mirror marks it used) and is freed
// VIEW_RECORD_GRACE_EPOCHS epochs after its last use (taking or dropping a reference is a use too), or
// VIEW_RECORD_KEEPER_GRACE_EPOCHS if the owner confirms the keeper is no longer needed by the title. A
// copy naming a freed record finds a newer generation in its id and gets a null view.
//
// Plain data, no device: unit tested. Thread safe. Records die only under the exclusive lock (ticks), and
// only with no reference, so references are taken lock-free while the count is above 0 and under the
// shared lock from 0. Using a record and dropping a reference are lock-free (both happen with every view
// made and every table mirrored); finding a record by key takes the shared lock.

#define VIEW_KEY_DESC_BYTES 64

// Set in ViewKey::view when `resource` is permanent for the process lifetime (page-table segment buffer)
// and `keeper == 0`: skips AddRef/Release/gpu_retire_batch refcount bouncing across cores.
#define VIEW_KEY_PERMANENT_RES 0x80000000u
// Set in ViewKey::view when a buffer ViewRecord pins a page-table segment range (see gpu_page_tables_segment_pin).
#define VIEW_KEY_PT_PINNED     0x40000000u
#define VIEW_KEY_FLAG_MASK     (VIEW_KEY_PERMANENT_RES | VIEW_KEY_PT_PINNED)

// What a key's description is.
enum ViewKeyKind : u32 {
    VIEW_KEY_SRV = 1,  // D3D12_SHADER_RESOURCE_VIEW_DESC
    VIEW_KEY_UAV,      // D3D12_UNORDERED_ACCESS_VIEW_DESC
    VIEW_KEY_SAMPLER,  // D3D12_SAMPLER_DESC
    VIEW_KEY_SAMPLER2, // D3D12_SAMPLER_DESC2
};

// A view, whole. Zero it first: keys compare as bytes, so what a view doesn't use must be zero.
struct ViewKey {
    u32 type_word; // the slot marker's type word (see DESCRIPTOR_MARKER_MAGIC)
    u32 view;      // ViewKeyKind
    u64 keeper;    // what the record keeps alive while it lives (the caller's object), 0 for nothing
    u64 resource;  // the desktop resource viewed (the record holds a reference), 0 for a null view
    u32 bits[8];   // the console descriptor (the descriptor shadow's dwords)
    u8 desc[VIEW_KEY_DESC_BYTES]; // the desktop view description
};
static_assert(sizeof(ViewKey) == 120, "view key layout");

// Record ids: the index in the low half, the record's generation (never 0) in the high half. 0 is no record.
#define VIEW_RECORD_NONE 0xFFFFFFFFu // no index

// Records live in chunks that are never freed (lock-free lookups), up to 4M of them.
#define VIEW_RECORD_CHUNK_SHIFT 8 // 256 records (48 KiB) per chunk: 256 shards otherwise each hold a 768 KiB chunk for a few hundred records
#define VIEW_RECORD_CHUNK       (1u << VIEW_RECORD_CHUNK_SHIFT)
#define VIEW_RECORD_MAX_CHUNKS  1024

// Epochs advance at most this often (view_records_tick): unreferenced records go some seconds after their
// last use, however fast or slow frames are. Mirror fast paths skip ViewRecord touches while within
// VIEW_RECORD_SKIP_EPOCHS (half the shorter grace window, keeping at least a full half-window safety margin).
#define VIEW_RECORD_EPOCH_MS            250
#define VIEW_RECORD_GRACE_EPOCHS        8
// The first tick may follow a release immediately. Allow four complete intervals after it.
#define VIEW_RECORD_KEEPER_GRACE_EPOCHS (1 + 1000 / VIEW_RECORD_EPOCH_MS)
#define VIEW_RECORD_SKIP_EPOCHS         (VIEW_RECORD_KEEPER_GRACE_EPOCHS / 2)
static_assert(VIEW_RECORD_SKIP_EPOCHS >= 2 &&
                  VIEW_RECORD_SKIP_EPOCHS * 2 <= VIEW_RECORD_KEEPER_GRACE_EPOCHS &&
                  VIEW_RECORD_KEEPER_GRACE_EPOCHS <= VIEW_RECORD_GRACE_EPOCHS,
              "skip window must not exceed half the shortest grace window");

enum ViewRecordState : u8 {
    VIEW_RECORD_FREE,
    VIEW_RECORD_RESERVED, // handed out to make a view in, not findable yet
    VIEW_RECORD_LIVE,
    VIEW_RECORD_DEAD, // freed: no id finds it; its payload goes an epoch later (view_records_take_dead)
};

struct alignas(64) ViewRecord {
    ViewKey key; // read-only while live
    u32 hash;
    u32 next;                 // hash chain while live, free list or nothing otherwise
    volatile LONG64 gen_refs; // low 32 bits: refs, high 32 bits: generation (atomic 64-bit CAS)
    volatile u32 used;        // the epoch it was last used in (made, mirrored, a reference taken or dropped)
    u32 died;                 // the epoch it died in
    volatile long listed;     // 1 while on the pending stack or the orphan list (see view_records_tick)
    u32 orphan_next;          // the pending stack's next record
    volatile u8 state;        // ViewRecordState
    u32 target_id; // Target texture to activate when this view is shown (0: none); set at construction
                   // while the caller owns the keeper, read-only while live, reset when reused
};
static_assert(
    sizeof(ViewRecord) == 192 && offsetof(ViewRecord, gen_refs) == 128,
    "ViewRecord splits read-only key/hash/next from mutable gen_refs/state across 64-byte cachelines");

// Optional callback fired on every ViewRecord refcount change (delta > 0 on acquire/insert/add_ref,
// delta < 0 on release) for records with a non-zero `key.keeper`.
typedef void (*ViewRecordRefCallback)(u64 keeper, s32 delta);

struct ViewRecords {
    alignas(64) SRWLOCK lock;
    alignas(64) u32* buckets; // hash chain heads
    u32 bucket_mask;
    volatile u32 count; // indices handed out so far (all inside chunks)
    u32 live;
    u32 free_head;  // free list through `next`
    u32 insert_seq; // bumped on every fresh insert under `lock`; lets insert skip redundant find()
    ViewRecordRefCallback on_ref;
    // Optional, called under the shard lock for zero-ref keepers. No locks or releases here.
    bool (*can_retire_early)(u64 keeper);
    // Records whose last reference was dropped since the last tick: a lock-free stack through orphan_next
    // (VIEW_RECORD_NONE: empty), which the tick moves to `orphans`.
    alignas(64) volatile long pending;
    alignas(64) volatile u32 epoch;
    u64 epoch_ms;                  // when the epoch began
    volatile u32 dead_ready_epoch; // `died` epoch of `dead[dead_head]`, or 0 when empty
    u32* orphans; // live records that had their last reference dropped (some were taken again since)
    u32 orphan_count;
    u32 orphan_capacity;
    u32* dead; // dead records, oldest first
    u32 dead_count;
    u32 dead_capacity;
    u32 dead_head; // first unpopped index in `dead`
    alignas(64) ViewRecord* volatile chunks[VIEW_RECORD_MAX_CHUNKS];
};

void view_records_init(ViewRecords* t);
// Frees the table's memory; payloads are the caller's to release first.
void view_records_free(ViewRecords* t);

u32 view_key_hash(const ViewKey& key);

// A key's description (and `view`) from a desktop view description, with only the bytes the view's
// dimension uses: the same view described with other bytes in unused union members or padding is the same
// record. The rest of the key is the caller's.
void view_key_srv(const D3D12_SHADER_RESOURCE_VIEW_DESC& d, ViewKey* key);
void view_key_uav(const D3D12_UNORDERED_ACCESS_VIEW_DESC& d, ViewKey* key);

inline u32 view_record_index(u64 id) {
    return (u32)id;
}

// The record at `index` (one handed out: reserved, live or dead).
inline ViewRecord* view_record_at(ViewRecords* t, u32 index) {
    return &t->chunks[index >> VIEW_RECORD_CHUNK_SHIFT][index & (VIEW_RECORD_CHUNK - 1)];
}

inline u32 view_record_refs(const ViewRecord* r) {
    return (u32) * (const volatile LONG64*)&r->gen_refs;
}

inline u32 view_record_generation(const ViewRecord* r) {
    return (u32)((u64) * (const volatile LONG64*)&r->gen_refs >> 32);
}

// Takes a reference to the live record of `key` (`hash`: view_key_hash): its id. 0 if there is none:
// `*reserved` is then a record index to make the view in, for view_records_insert (or _unreserve), or
// VIEW_RECORD_NONE if the table is full.
u64 view_records_acquire(ViewRecords* t, const ViewKey& key, u32 hash, u32* reserved);

// Makes the reserved record live with `key` and one reference: its id. If another thread made the same
// view meanwhile, that record's id instead (a reference taken), `index` goes back and `*fresh` is false:
// the caller releases what it took for the record. 0 (not fresh) if out of memory.
u64 view_records_insert(ViewRecords* t, u32 index, const ViewKey& key, u32 hash, bool* fresh);

// Hands back a reserved record not made live.
void view_records_unreserve(ViewRecords* t, u32 index);

// Takes another reference to the live record `id` names (a slot copied through the API), also one no slot
// references any more (a slot the title copied a marker into, then copied through the API); false if the
// record is gone. Lock-free unless the record is unreferenced.
bool view_records_add_ref(ViewRecords* t, u64 id);
// Takes `count` references to the live record `id` names in one atomic op; false if the record is gone.
// Lock-free unless the record is unreferenced.
bool view_records_add_ref_n(ViewRecords* t, u64 id, u32 count);

// Drops a reference (0: none). The last one starts the record's grace period. Lock-free.
void view_records_release(ViewRecords* t, u64 id);
// Drops `count` references in one atomic op (0: none). The last one starts the grace period. Lock-free.
void view_records_release_n(ViewRecords* t, u64 id, u32 count);

// The live record `id` names, marked used this epoch; nullptr if it is gone (or `id` names none). Lock-free.
// The record stays readable for at least an epoch after it dies, so a reader done within that is safe.
const ViewRecord* view_records_use(ViewRecords* t, u64 id);

// Advances the epoch if VIEW_RECORD_EPOCH_MS passed since it began (`now_ms`: a millisecond clock), and
// then frees the unreferenced records unused for their grace period. True if the epoch advanced.
bool view_records_tick(ViewRecords* t, u64 now_ms);

// Lock-free hint: whether at least one dead record is old enough for view_records_take_dead.
inline bool view_records_has_dead(const ViewRecords* t) {
    u32 ready = *(const volatile u32*)&t->dead_ready_epoch;
    return ready != 0 && ready < *(const volatile u32*)&t->epoch;
}

// Up to `max` records dead for at least an epoch (no reader can still be using them): their indices, whose
// keys stay readable until view_records_recycle hands them back, after the caller released the payloads.
u32 view_records_take_dead(ViewRecords* t, u32* out, u32 max);
void view_records_recycle(ViewRecords* t, const u32* indices, u32 count);
