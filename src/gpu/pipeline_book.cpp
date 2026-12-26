#include "gpu/pipeline_book.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "common/log.h"

#define BOOK_MAGIC       0x42504c53u // "SLPB"
// Format 3: pipelines as titles create them from their descriptions. Books of formats 1 and 2 hold the
// console runtime's precompiled pipelines, which are refused now (titles create others in their place):
// they are neither read nor carried over.
#define BOOK_FORMAT      3u
#define BOOK_FILE        L"pipelines.book"
#define WARM_MAGIC       0x57504c53u // "SLPW"
#define WARM_FORMAT      1u
#define WARM_FILE        L"warmed.log"
#define BOOK_MAX_FILE    (256u << 20) // nothing near this; a larger file is damaged
#define BOOK_MAX_ENTRIES (1u << 20)

enum BookRecordKind : u32 {
    RECORD_PIPELINE = 1,
    RECORD_SIGNATURE = 2,
    RECORD_RECIPE = 3,
};

static_assert(sizeof(BookPipeline) == 40, "book entry layout");
// The recipe record is the structure's bytes, PipelineFixedState included: a change in either needs
// BOOK_FORMAT bumped.
static_assert(sizeof(PipelineOutputs) == 16 && sizeof(PipelineFixedState) == 984 &&
                  sizeof(BookRecipe) == 1048,
              "book recipe layout");

static u64 fnv(const void* data, usize size, u64 h) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

#define FNV_BASIS 0xcbf29ce484222325ull

u64 book_hash(const void* data, usize size) {
    return fnv(data, size, FNV_BASIS);
}

u64 book_entry_id(const BookPipeline& p) {
    u64 h = fnv(&p.identity, 8, FNV_BASIS);
    return fnv(&p.signature, 8, h);
}

u64 book_recipe_id(const BookRecipe& r) {
    // Seeded apart from compute entry IDs: both share the warm log.
    u64 h = fnv("recipe", 6, FNV_BASIS);
    h = fnv(&r.identity, 8, h);
    h = fnv(&r.signature, 8, h);
    h = fnv(&r.outputs, sizeof(r.outputs), h);
    u32 flags = r.flags & ~RECIPE_UNDRAWN; // the same desktop pipeline once drawn
    return fnv(&flags, 4, h);
}

// --- the book in memory ------------------------------------------------------------------------------

void book_init(PipelineBook* book) {
    book->pipelines = {};
    book->signatures = {};
    book->blobs = {};
    book->index = nullptr;
    book->index_size = 0;
    book->recipes = {};
    book->recipe_index = nullptr;
    book->recipe_index_size = 0;
    book->undrawn = {};
    book->stages = nullptr;
    book->stage_count = book->stage_slots = 0;
}

void book_free(PipelineBook* book) {
    book->pipelines.release();
    book->signatures.release();
    book->blobs.release();
    free(book->index);
    book->index = nullptr;
    book->index_size = 0;
    book->recipes.release();
    free(book->recipe_index);
    book->recipe_index = nullptr;
    book->recipe_index_size = 0;
    book->undrawn.release();
    free(book->stages);
    book->stages = nullptr;
    book->stage_count = book->stage_slots = 0;
}

static u32 home_slot(const PipelineBook* book, u64 identity) {
    return (u32)(identity ^ identity >> 32) & (book->index_size - 1);
}

// Entries of one identity sit in the probe sequence from its home slot: found by walking it to a free
// slot. The index is never full (kept at most half used).
static void index_insert(PipelineBook* book, u32 entry) {
    u32 slot = home_slot(book, book->pipelines[entry].identity);
    while (book->index[slot])
        slot = (slot + 1) & (book->index_size - 1);
    book->index[slot] = entry + 1;
}

static void grow_index(PipelineBook* book) {
    u32 size = book->index_size ? book->index_size * 2 : 256;
    while (size < book->pipelines.count * 2 + 2)
        size *= 2;
    u32* index = (u32*)calloc(size, sizeof(u32));
    if (!index)
        FATAL("out of memory for the pipeline book index");
    free(book->index);
    book->index = index;
    book->index_size = size;
    for (u32 i = 0; i < book->pipelines.count; i++)
        index_insert(book, i);
}

static s64 find_entry(const PipelineBook* book, u64 identity, u64 signature) {
    if (!book->index_size)
        return -1;
    for (u32 slot = home_slot(book, identity); book->index[slot];
         slot = (slot + 1) & (book->index_size - 1)) {
        const BookPipeline& p = book->pipelines[book->index[slot] - 1];
        if (p.identity == identity && p.signature == signature)
            return book->index[slot] - 1;
    }
    return -1;
}

const BookPipeline* book_find(const PipelineBook* book, u64 identity, u64 signature) {
    s64 i = find_entry(book, identity, signature);
    return i < 0 ? nullptr : &book->pipelines[(u32)i];
}

u32 book_driver_ms(const PipelineBook* book, u64 identity) {
    u32 ms = 0;
    if (!book->index_size)
        return 0;
    for (u32 slot = home_slot(book, identity); book->index[slot];
         slot = (slot + 1) & (book->index_size - 1)) {
        const BookPipeline& p = book->pipelines[book->index[slot] - 1];
        if (p.identity == identity && p.driver_ms > ms)
            ms = p.driver_ms;
    }
    return ms;
}

const BookSignature* book_find_signature(const PipelineBook* book, u64 hash) {
    // Titles have tens of root signatures, a few hundred with inline sampler variants: a scan is enough.
    for (u32 i = 0; i < book->signatures.count; i++)
        if (book->signatures[i].hash == hash)
            return &book->signatures[i];
    return nullptr;
}

u32 book_merge(PipelineBook* book, const BookPipeline& p, bool dry_run) {
    s64 found = find_entry(book, p.identity, p.signature);
    if (found < 0) {
        if (dry_run)
            return BOOK_CHANGE_NEW;
        if (book->pipelines.count >= BOOK_MAX_ENTRIES)
            return BOOK_CHANGE_NONE;
        BookPipeline entry = p;
        entry.unused = 0;
        book->pipelines.push(entry);
        if (book->pipelines.count * 2 > book->index_size)
            grow_index(book);
        else
            index_insert(book, book->pipelines.count - 1);
        return BOOK_CHANGE_NEW;
    }
    BookPipeline& e = book->pipelines[(u32)found];
    u32 change = BOOK_CHANGE_NONE;
    if (p.program && (p.program != e.program || p.code_size != e.code_size))
        change |= BOOK_CHANGE_PROGRAM;
    if (p.flags & ~e.flags)
        change |= BOOK_CHANGE_FLAGS;
    if (p.driver_ms > e.driver_ms)
        change |= BOOK_CHANGE_TIME;
    if (dry_run)
        return change;
    if (change & BOOK_CHANGE_PROGRAM) {
        e.program = p.program;
        e.code_size = p.code_size;
    }
    e.flags |= p.flags;
    if (p.driver_ms > e.driver_ms)
        e.driver_ms = p.driver_ms;
    return change;
}

// --- recipes ---
//
// Indexed as entries are, by identity: the recipes of one identity (its sets of formats, root signature
// variants) sit in the probe sequence from its home slot.

static u32 recipe_home(const PipelineBook* book, u64 identity) {
    return (u32)(identity ^ identity >> 32) & (book->recipe_index_size - 1);
}

static void recipe_index_insert(PipelineBook* book, u32 recipe) {
    u32 slot = recipe_home(book, book->recipes[recipe].identity);
    while (book->recipe_index[slot])
        slot = (slot + 1) & (book->recipe_index_size - 1);
    book->recipe_index[slot] = recipe + 1;
}

static void grow_recipe_index(PipelineBook* book) {
    u32 size = book->recipe_index_size ? book->recipe_index_size * 2 : 256;
    while (size < book->recipes.count * 2 + 2)
        size *= 2;
    u32* index = (u32*)calloc(size, sizeof(u32));
    if (!index)
        FATAL("out of memory for the pipeline book index");
    free(book->recipe_index);
    book->recipe_index = index;
    book->recipe_index_size = size;
    for (u32 i = 0; i < book->recipes.count; i++)
        recipe_index_insert(book, i);
}

static s64 find_recipe(const PipelineBook* book, u64 identity, u64 id) {
    if (!book->recipe_index_size)
        return -1;
    for (u32 slot = recipe_home(book, identity); book->recipe_index[slot];
         slot = (slot + 1) & (book->recipe_index_size - 1)) {
        const BookRecipe& r = book->recipes[book->recipe_index[slot] - 1];
        if (r.identity == identity && book_recipe_id(r) == id)
            return book->recipe_index[slot] - 1;
    }
    return -1;
}

// The recipe of the same pipeline drawn to the same formats, whatever its root signature.
static s64 find_recipe_of(const PipelineBook* book, const BookRecipe& r) {
    if (!book->recipe_index_size)
        return -1;
    for (u32 slot = recipe_home(book, r.identity); book->recipe_index[slot];
         slot = (slot + 1) & (book->recipe_index_size - 1)) {
        const BookRecipe& e = book->recipes[book->recipe_index[slot] - 1];
        if (e.identity == r.identity && e.flags == r.flags &&
            !memcmp(&e.outputs, &r.outputs, sizeof(r.outputs)))
            return book->recipe_index[slot] - 1;
    }
    return -1;
}

const BookRecipe* book_find_recipe(const PipelineBook* book, u64 identity, u64 id) {
    s64 i = find_recipe(book, identity, id);
    return i < 0 ? nullptr : &book->recipes[(u32)i];
}

static bool has_recipe_identity(const PipelineBook* book, u64 identity) {
    if (!book->recipe_index_size)
        return false;
    for (u32 slot = recipe_home(book, identity); book->recipe_index[slot];
         slot = (slot + 1) & (book->recipe_index_size - 1))
        if (book->recipes[book->recipe_index[slot] - 1].identity == identity)
            return true;
    return false;
}

u32 book_recipe_outputs(const PipelineBook* book, u64 identity, PipelineOutputs* out, u32 max) {
    if (!book->recipe_index_size || !max)
        return 0;
    if (max > PIPELINE_BOOK_MAX_OUTPUTS)
        max = PIPELINE_BOOK_MAX_OUTPUTS;
    // Probe order isn't recording order, the recipes' indices are: the identity's recipes sorted by index
    // (an identity has a few: one per set of formats and root signature variant).
    u32 found[64];
    u32 count = 0;
    for (u32 slot = recipe_home(book, identity); book->recipe_index[slot] && count < ARRAY_COUNT(found);
         slot = (slot + 1) & (book->recipe_index_size - 1)) {
        u32 i = book->recipe_index[slot] - 1;
        if (book->recipes[i].identity != identity)
            continue;
        u32 at = count++;
        for (; at > 0 && found[at - 1] > i; at--)
            found[at] = found[at - 1];
        found[at] = i;
    }
    u32 taken = 0;
    for (u32 k = 0; k < count && taken < max; k++) {
        const PipelineOutputs& o = book->recipes[found[k]].outputs;
        bool seen = false;
        for (u32 j = 0; j < taken && !seen; j++)
            seen = memcmp(&out[j], &o, sizeof(o)) == 0;
        if (!seen)
            out[taken++] = o;
    }
    return taken;
}

static u64 stage_id(u64 program, u64 signature) {
    u64 h = fnv(&signature, 8, fnv(&program, 8, FNV_BASIS));
    return h ? h : 1;
}

// The slot holding `id`, or the free one it goes to.
static u32 stage_slot(const u64* stages, u32 slots, u64 id) {
    u32 slot = (u32)(id ^ id >> 32) & (slots - 1);
    while (stages[slot] && stages[slot] != id)
        slot = (slot + 1) & (slots - 1);
    return slot;
}

bool book_has_stage(const PipelineBook* book, u64 program, u64 signature) {
    if (!book->stage_slots)
        return false;
    return book->stages[stage_slot(book->stages, book->stage_slots, stage_id(program, signature))] != 0;
}

static void add_stages(PipelineBook* book, const BookRecipe& r) {
    if (book->stage_slots < (book->stage_count + 2) * 2) {
        u32 slots = book->stage_slots ? book->stage_slots * 2 : 256;
        u64* stages = (u64*)calloc(slots, sizeof(u64));
        if (!stages)
            FATAL("out of memory for the pipeline book index");
        for (u32 i = 0; i < book->stage_slots; i++)
            if (book->stages[i])
                stages[stage_slot(stages, slots, book->stages[i])] = book->stages[i];
        free(book->stages);
        book->stages = stages;
        book->stage_slots = slots;
    }
    for (u32 i = 0; i < 2; i++) {
        if (!r.programs[i])
            continue;
        u64 id = stage_id(r.programs[i], r.signature);
        u64* slot = &book->stages[stage_slot(book->stages, book->stage_slots, id)];
        book->stage_count += !*slot;
        *slot = id;
    }
}

static u32 merge_undrawn(PipelineBook* book, const BookRecipe& r, bool dry_run) {
    bool wanted = false;
    for (u32 i = 0; i < 2; i++)
        wanted |= r.programs[i] && !book_has_stage(book, r.programs[i], r.signature);
    if (!wanted || book->undrawn.count >= BOOK_MAX_ENTRIES)
        return BOOK_CHANGE_NONE;
    if (!dry_run) {
        book->undrawn.push(r);
        add_stages(book, r);
    }
    return BOOK_CHANGE_NEW;
}

u32 book_merge_recipe(PipelineBook* book, const BookRecipe& r, bool dry_run) {
    if (r.flags & RECIPE_UNDRAWN)
        return merge_undrawn(book, r, dry_run);
    s64 found = find_recipe_of(book, r);
    if (found < 0) {
        if (dry_run)
            return BOOK_CHANGE_NEW;
        if (book->recipes.count >= BOOK_MAX_ENTRIES)
            return BOOK_CHANGE_NONE;
        book->recipes.push(r);
        if (book->recipes.count * 2 > book->recipe_index_size)
            grow_recipe_index(book);
        else
            recipe_index_insert(book, book->recipes.count - 1);
        add_stages(book, r);
        return BOOK_CHANGE_NEW;
    }
    BookRecipe& e = book->recipes[(u32)found];
    if (r.signature != e.signature) {
        if (!dry_run) {
            u32 driver_ms = r.driver_ms > e.driver_ms ? r.driver_ms : e.driver_ms;
            e = r;
            e.driver_ms = driver_ms;
            add_stages(book, r);
        }
        return BOOK_CHANGE_NEW;
    }
    if (r.driver_ms <= e.driver_ms)
        return BOOK_CHANGE_NONE;
    if (!dry_run)
        e.driver_ms = r.driver_ms;
    return BOOK_CHANGE_TIME;
}

bool book_add_signature(PipelineBook* book, u64 hash, const void* blob, u32 size) {
    if (!size || size > BOOK_SIGNATURE_MAX || book_find_signature(book, hash))
        return false;
    BookSignature s = {hash, book->blobs.count, size};
    memcpy(book->blobs.grow(size), blob, size);
    book->signatures.push(s);
    return true;
}

// --- records -----------------------------------------------------------------------------------------

static u64 record_check(u32 kind, u32 size, const u8* payload, u64 seed) {
    u32 head[2] = {kind, size};
    u64 h = fnv(head, sizeof(head), FNV_BASIS ^ seed);
    return fnv(payload, size, h);
}

static usize encode_record(u32 kind, const void* payload, u32 size, u64 seed, u8* out) {
    u32 head[2] = {kind, size};
    memcpy(out, head, 8);
    memcpy(out + 8, payload, size);
    u64 check = record_check(kind, size, out + 8, seed);
    memcpy(out + 8 + size, &check, 8);
    return 16 + (usize)size;
}

usize book_signature_record_bytes(u32 blob_size) {
    return 16 + 8 + (usize)blob_size;
}

usize book_encode_pipeline(const BookPipeline& p, u64 seed, u8* out) {
    BookPipeline clean = p;
    clean.unused = 0;
    return encode_record(RECORD_PIPELINE, &clean, sizeof(clean), seed, out);
}

usize book_encode_signature(u64 hash, const void* blob, u32 size, u64 seed, u8* out) {
    // The payload is the hash, then the blob; written in place to avoid a copy of the blob.
    u32 head[2] = {RECORD_SIGNATURE, 8 + size};
    memcpy(out, head, 8);
    memcpy(out + 8, &hash, 8);
    memcpy(out + 16, blob, size);
    u64 check = record_check(RECORD_SIGNATURE, 8 + size, out + 8, seed);
    memcpy(out + 16 + size, &check, 8);
    return book_signature_record_bytes(size);
}

usize book_encode_recipe(const BookRecipe& r, u64 seed, u8* out) {
    return encode_record(RECORD_RECIPE, &r, sizeof(r), seed, out);
}

usize book_decode(PipelineBook* book, const u8* data, usize size, u64 seed) {
    usize at = 0;
    while (size - at >= 16) {
        u32 head[2];
        memcpy(head, data + at, 8);
        u32 kind = head[0], payload = head[1];
        if (payload > size - at - 16)
            break; // a record cut short
        u64 check;
        memcpy(&check, data + at + 8 + payload, 8);
        if (check != record_check(kind, payload, data + at + 8, seed))
            break;
        const u8* p = data + at + 8;
        if (kind == RECORD_PIPELINE && payload == sizeof(BookPipeline)) {
            BookPipeline entry;
            memcpy(&entry, p, sizeof(entry));
            book_merge(book, entry);
        } else if (kind == RECORD_SIGNATURE && payload > 8) {
            u64 hash;
            memcpy(&hash, p, 8);
            book_add_signature(book, hash, p + 8, payload - 8);
        } else if (kind == RECORD_RECIPE && payload == sizeof(BookRecipe)) {
            BookRecipe r;
            memcpy(&r, p, sizeof(r));
            book_merge_recipe(book, r);
        } else {
            break; // a kind this format doesn't have: damage
        }
        at += 16 + (usize)payload;
    }
    return at;
}

usize book_encoded_bytes(const PipelineBook* book) {
    usize size = (usize)book->pipelines.count * BOOK_PIPELINE_RECORD_BYTES +
                 ((usize)book->recipes.count + book->undrawn.count) * BOOK_RECIPE_RECORD_BYTES;
    for (u32 i = 0; i < book->signatures.count; i++)
        size += book_signature_record_bytes(book->signatures[i].size);
    return size;
}

usize book_encode_all(const PipelineBook* book, u64 seed, u8* out) {
    // Signatures first, as appends write them: an entry is never read before its signature.
    usize at = 0;
    for (u32 i = 0; i < book->signatures.count; i++) {
        const BookSignature& s = book->signatures[i];
        at += book_encode_signature(s.hash, book->blobs.data + s.offset, s.size, seed, out + at);
    }
    for (u32 i = 0; i < book->pipelines.count; i++)
        at += book_encode_pipeline(book->pipelines[i], seed, out + at);
    for (u32 i = 0; i < book->recipes.count; i++)
        at += book_encode_recipe(book->recipes[i], seed, out + at);
    for (u32 i = 0; i < book->undrawn.count; i++)
        at += book_encode_recipe(book->undrawn[i], seed, out + at);
    return at;
}

static bool has_identity(const PipelineBook* book, u64 identity) {
    if (!book->index_size)
        return false;
    for (u32 slot = home_slot(book, identity); book->index[slot]; slot = (slot + 1) & (book->index_size - 1))
        if (book->pipelines[book->index[slot] - 1].identity == identity)
            return true;
    return false;
}

// The root signature a recipe of an older book is made with now. Quad sample mask variants had one of their
// own, with room for the mask; they take that of the same pipeline drawn without (if it was), whose user
// data holds the mask.
static u64 carried_signature(const PipelineBook* from, const BookRecipe& r) {
    if (!r.outputs.quad_mask)
        return r.signature;
    for (u32 slot = recipe_home(from, r.identity); from->recipe_index[slot];
         slot = (slot + 1) & (from->recipe_index_size - 1)) {
        const BookRecipe& e = from->recipes[from->recipe_index[slot] - 1];
        if (e.identity == r.identity && !e.outputs.quad_mask)
            return e.signature;
    }
    return r.signature;
}

u32 book_carry(PipelineBook* into, const PipelineBook* from, bool (*keep)(u64 program), u32* dropped) {
    *dropped = 0;
    // Which identities `into` had before: one book may hold several entries of an identity (root
    // signature variants), all carried together.
    bool* known = (bool*)malloc((usize)from->pipelines.count + 1);
    if (!known)
        return 0;
    for (u32 i = 0; i < from->pipelines.count; i++)
        known[i] = has_identity(into, from->pipelines[i].identity);
    u32 added = 0;
    for (u32 i = 0; i < from->pipelines.count; i++) {
        const BookPipeline& e = from->pipelines[i];
        const BookSignature* s = book_find_signature(from, e.signature);
        if (known[i] || !s)
            continue; // a newer book's entries of the identity win; one without its signature is no use
        if (keep && (!e.program || !keep(e.program))) {
            (*dropped)++;
            continue;
        }
        book_add_signature(into, s->hash, from->blobs.data + s->offset, s->size);
        added += book_merge(into, e) == BOOK_CHANGE_NEW;
    }
    free(known);
    // Recipes the same way, by identity.
    known = (bool*)malloc((usize)from->recipes.count + 1);
    if (!known)
        return added;
    for (u32 i = 0; i < from->recipes.count; i++)
        known[i] = has_recipe_identity(into, from->recipes[i].identity);
    for (u32 i = 0; i < from->recipes.count; i++) {
        BookRecipe r = from->recipes[i];
        r.signature = carried_signature(from, r);
        const BookSignature* s = book_find_signature(from, r.signature);
        if (known[i] || !s)
            continue;
        if (keep && (!r.programs[0] || !keep(r.programs[0]) || (r.programs[1] && !keep(r.programs[1])))) {
            (*dropped)++;
            continue;
        }
        book_add_signature(into, s->hash, from->blobs.data + s->offset, s->size);
        added += book_merge_recipe(into, r) == BOOK_CHANGE_NEW;
    }
    free(known);
    // Undrawn ones whose programs `into` has in no recipe.
    for (u32 i = 0; i < from->undrawn.count; i++) {
        const BookRecipe& r = from->undrawn[i];
        const BookSignature* s = book_find_signature(from, r.signature);
        if (!s || book_merge_recipe(into, r, true) != BOOK_CHANGE_NEW)
            continue;
        if (keep && ((r.programs[0] && !keep(r.programs[0])) || (r.programs[1] && !keep(r.programs[1])))) {
            (*dropped)++;
            continue;
        }
        book_add_signature(into, s->hash, from->blobs.data + s->offset, s->size);
        added += book_merge_recipe(into, r) == BOOK_CHANGE_NEW;
    }
    return added;
}

// --- warming -----------------------------------------------------------------------------------------

static int compare_u64(const void* a, const void* b) {
    u64 x = *(const u64*)a, y = *(const u64*)b;
    return x < y ? -1 : x > y;
}

void warm_set_sort(WarmSet* set) {
    if (set->ids.count)
        qsort(set->ids.data, set->ids.count, sizeof(u64), compare_u64);
}

bool warm_set_has(const WarmSet* set, u64 id) {
    return set->ids.count && bsearch(&id, set->ids.data, set->ids.count, sizeof(u64), compare_u64);
}

static const PipelineBook* g_order_book; // qsort takes no context

static int compare_warm(const void* a, const void* b) {
    u32 i = *(const u32*)a, k = *(const u32*)b;
    const BookPipeline& x = g_order_book->pipelines[i];
    const BookPipeline& y = g_order_book->pipelines[k];
    if (x.driver_ms != y.driver_ms)
        return x.driver_ms > y.driver_ms ? -1 : 1;
    return i < k ? -1 : i > k; // the order they were first recorded in
}

u32 book_warm_order(const PipelineBook* book, const WarmSet* done, u32* out, bool never_dispatched) {
    u32 count = 0;
    for (u32 i = 0; i < book->pipelines.count; i++) {
        const BookPipeline& p = book->pipelines[i];
        // Those a dispatch used, or the others, which come last: the title may never need them.
        if (((p.flags & BOOK_DISPATCHED) == 0) == never_dispatched && p.program &&
            book_find_signature(book, p.signature) && !warm_set_has(done, book_entry_id(p)))
            out[count++] = i;
    }
    // Only ever sorted by the thread warming before the title starts.
    g_order_book = book;
    if (count)
        qsort(out, count, sizeof(u32), compare_warm);
    g_order_book = nullptr;
    return count;
}

static u32 recipe_warm_order(const PipelineBook* book, const Array<BookRecipe>& recipes, const WarmSet* done,
                             u32* out) {
    u32 count = 0;
    for (u32 i = 0; i < recipes.count; i++) {
        const BookRecipe& r = recipes[i];
        if (r.programs[0] && book_find_signature(book, r.signature) && !warm_set_has(done, book_recipe_id(r)))
            out[count++] = i;
    }
    return count;
}

u32 book_recipe_warm_order(const PipelineBook* book, const WarmSet* done, u32* out) {
    return recipe_warm_order(book, book->recipes, done, out);
}

u32 book_replay_order(const PipelineBook* book, BookReplay* out, u32 capacity) {
    u32 count = 0;
    auto consider = [&](BookReplay item, u64 signature) {
        if (item.driver_ms < PIPELINE_SLOW_MS ||
            (count == capacity && (!count || item.driver_ms <= out[count - 1].driver_ms)) ||
            !book_find_signature(book, signature))
            return;
        // Upper bound preserves recording order on ties. The array never grows with the book.
        u32 lo = 0, hi = count;
        while (lo < hi) {
            u32 mid = lo + (hi - lo) / 2;
            if (out[mid].driver_ms >= item.driver_ms)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (count < capacity)
            count++;
        memmove(out + lo + 1, out + lo, (count - lo - 1) * sizeof(*out));
        out[lo] = item;
    };
    for (u32 i = 0; i < book->recipes.count; i++) {
        const BookRecipe& r = book->recipes[i];
        if (r.programs[0])
            consider({i, r.driver_ms, false}, r.signature);
    }
    for (u32 i = 0; i < book->pipelines.count; i++) {
        const BookPipeline& p = book->pipelines[i];
        if (p.program && (p.flags & BOOK_DISPATCHED))
            consider({i, p.driver_ms, true}, p.signature);
    }
    return count;
}

#define UNDRAWN_NEAR 16 // places in the order recorded, to either side

u32 book_undrawn_warm_order(const PipelineBook* book, const WarmSet* done, u32* out, bool near_drawn) {
    u32 count = recipe_warm_order(book, book->undrawn, done, out);
    if (!near_drawn || !count)
        return count;
    u32 total = book->undrawn.count;
    u64* keys = (u64*)malloc((usize)count * sizeof(u64)); // the distance, then the index
    u32* distance = (u32*)malloc((usize)total * sizeof(u32));
    bool* used_up = (bool*)malloc(total); // draws used all its programs: their recipes make those
    if (!keys || !distance || !used_up) {
        free(keys);
        free(distance);
        free(used_up);
        return 0;
    }
    PipelineBook drawn = {}; // only the pairs of the drawn recipes
    for (u32 i = 0; i < book->recipes.count; i++)
        add_stages(&drawn, book->recipes[i]);
    u32 from = UNDRAWN_NEAR;
    for (u32 i = 0; i < total; i++) {
        const BookRecipe& r = book->undrawn[i];
        u32 programs = 0, used = 0;
        for (u32 k = 0; k < 2; k++) {
            programs += r.programs[k] != 0;
            used += r.programs[k] && book_has_stage(&drawn, r.programs[k], r.signature);
        }
        used_up[i] = used == programs;
        distance[i] = from = used ? 0 : from + 1;
    }
    book_free(&drawn);
    for (u32 i = total - 1; i-- > 0;)
        if (distance[i + 1] + 1 < distance[i])
            distance[i] = distance[i + 1] + 1;
    u32 kept = 0;
    for (u32 i = 0; i < count; i++)
        if (!used_up[out[i]] && distance[out[i]] <= UNDRAWN_NEAR)
            keys[kept++] = (u64)distance[out[i]] << 32 | out[i];
    if (kept)
        qsort(keys, kept, sizeof(u64), compare_u64);
    for (u32 i = 0; i < kept; i++)
        out[i] = (u32)keys[i];
    free(keys);
    free(distance);
    free(used_up);
    return kept;
}

struct WarmRecord {
    u64 id;
    u32 outcome;
    u32 detail;
    u64 check;
};

static_assert(sizeof(WarmRecord) == WARM_LOG_RECORD_BYTES, "warm log record layout");

void warm_log_encode_header(u64 fingerprint, u8* out) {
    u32 head[2] = {WARM_MAGIC, WARM_FORMAT};
    memcpy(out, head, 8);
    memcpy(out + 8, &fingerprint, 8);
}

void warm_log_encode(u64 id, WarmOutcome outcome, u64 fingerprint, u8* out) {
    WarmRecord r = {id, outcome, 0, 0};
    // Older readers ignore MADE. An unknown outcome would truncate the log and discard
    // subsequent crash/hang records on downgrade. The old reserved word was always zero.
    if (outcome == WARM_OUTCOME_REFUSED || outcome == WARM_OUTCOME_FLAT) {
        r.outcome = WARM_OUTCOME_MADE;
        r.detail = outcome;
    }
    r.check = fnv(&r, 16, FNV_BASIS ^ fingerprint);
    memcpy(out, &r, sizeof(r));
}

static bool holds_id(const Array<u64>& ids, u64 id) {
    for (u32 i = 0; i < ids.count; i++)
        if (ids[i] == id)
            return true;
    return false;
}

static void remove_id(Array<u64>* ids, u64 id) { // the others keep their order
    u32 kept = 0;
    for (u32 i = 0; i < ids->count; i++)
        if ((*ids)[i] != id)
            (*ids)[kept++] = (*ids)[i];
    ids->count = kept;
}

// `bad`: what failed and wasn't made since, which the title's process leaves alone. `done`: what the warm-up
// leaves out, having failed twice or been refused. Failures are a handful at most.
static usize warm_log_read(const u8* data, usize size, u64 fingerprint, WarmSet* bad, WarmSet* done,
                           Array<u64>* flat = nullptr) {
    u8 header[WARM_LOG_HEADER_BYTES];
    warm_log_encode_header(fingerprint, header);
    if (size < sizeof(header) || memcmp(data, header, sizeof(header)) != 0)
        return 0;
    usize at = sizeof(header);
    for (; size - at >= sizeof(WarmRecord); at += sizeof(WarmRecord)) {
        WarmRecord r;
        memcpy(&r, data + at, sizeof(r));
        if (r.check != fnv(&r, 16, FNV_BASIS ^ fingerprint) ||
            (r.outcome != WARM_OUTCOME_MADE && r.outcome != WARM_OUTCOME_BAD))
            break;
        // What is made is what the pipeline store holds: a record of a made pipeline only ends its failures.
        if (r.outcome == WARM_OUTCOME_MADE && !r.detail) {
            remove_id(&bad->ids, r.id);
            if (done)
                remove_id(&done->ids, r.id);
        }
        bool failed_before = r.outcome == WARM_OUTCOME_BAD && holds_id(bad->ids, r.id);
        if (r.outcome == WARM_OUTCOME_BAD && !failed_before)
            bad->ids.push(r.id);
        if (done && (failed_before || r.detail == WARM_OUTCOME_REFUSED))
            done->ids.push(r.id);
        if (flat && r.detail == WARM_OUTCOME_FLAT)
            flat->push(r.id);
    }
    return at;
}

usize warm_log_decode(const u8* data, usize size, u64 fingerprint, WarmSet* set) {
    return warm_log_read(data, size, fingerprint, set, nullptr);
}

// --- files -------------------------------------------------------------------------------------------

// The book and the warm log: in memory under `lock` (held briefly, never across file access), their
// files appended to under `file_lock` (only by background work, and the warm-up before titles start).
static struct {
    bool open;
    u64 generation;
    PipelineBook book;
    SRWLOCK lock;
    HANDLE file; // INVALID_HANDLE_VALUE: read only, or no file
    SRWLOCK file_lock;
    HANDLE warm; // the warm log, or INVALID_HANDLE_VALUE
    u64 warm_fingerprint;
    WarmSet warm_done;     // the failures it held when opened (sorted)
    Array<u64> warm_added; // what this process added since
    Array<u64> warm_flat;  // programs built flat (WARM_OUTCOME_FLAT): a handful at most
} g_book = {false, 0, {}, SRWLOCK_INIT, INVALID_HANDLE_VALUE, SRWLOCK_INIT, INVALID_HANDLE_VALUE, 0, {}, {}};

// Reads all of `f` (malloc'ed, *size bytes), or nullptr.
static u8* read_all(HANDLE f, usize* size) {
    LARGE_INTEGER length;
    if (!GetFileSizeEx(f, &length) || length.QuadPart < 0 || length.QuadPart > BOOK_MAX_FILE)
        return nullptr;
    *size = (usize)length.QuadPart;
    u8* data = (u8*)malloc(*size ? *size : 1);
    DWORD read = 0;
    LARGE_INTEGER start = {};
    if (!data || !SetFilePointerEx(f, start, nullptr, FILE_BEGIN) ||
        (*size && (!ReadFile(f, data, (DWORD)*size, &read, nullptr) || read != *size))) {
        free(data);
        return nullptr;
    }
    return data;
}

static bool write_all(HANDLE f, const void* data, usize size) {
    DWORD written = 0;
    return WriteFile(f, data, (DWORD)size, &written, nullptr) && written == size;
}

// Appends `data` whole or not at all: a write that fails partway (a full disk) is cut off again, so that
// the records appended after it aren't lost behind a torn one when the file is next read.
static bool append(HANDLE f, const void* data, usize size) {
    LARGE_INTEGER zero = {}, end;
    if (!SetFilePointerEx(f, zero, &end, FILE_END))
        return false;
    if (write_all(f, data, size))
        return true;
    DWORD error = GetLastError();
    if (SetFilePointerEx(f, end, nullptr, FILE_BEGIN))
        SetEndOfFile(f);
    SetLastError(error);
    return false;
}

// Cuts `f` back to `valid` bytes and leaves the file pointer there; with `header` (and `valid` 0), the
// file starts over with it.
static bool cut_back(HANDLE f, usize valid, const u8* header, usize header_size) {
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG)valid;
    if (!SetFilePointerEx(f, at, nullptr, FILE_BEGIN) || !SetEndOfFile(f))
        return false;
    return valid || write_all(f, header, header_size);
}

static void book_header_of(u32 format, u64 generation, u8* out) {
    u32 head[2] = {BOOK_MAGIC, format};
    memcpy(out, head, 8);
    memcpy(out + 8, &generation, 8);
}

static void book_header(u64 generation, u8* out) {
    book_header_of(BOOK_FORMAT, generation, out);
}

// The format of the book in `data` if its header names `generation` (which seeds its records' checks) and
// the format this build reads, else 0.
static u32 book_format(const u8* data, usize size, u64 generation) {
    u8 header[16];
    book_header_of(BOOK_FORMAT, generation, header);
    return data && size >= sizeof(header) && memcmp(data, header, sizeof(header)) == 0 ? BOOK_FORMAT : 0;
}

// --- carrying a book over ---

#define CARRY_CANDIDATES 8 // the most recently written books looked at

struct BookCandidate {
    u64 generation;
    u64 written; // the book's last write time
};

// The generation a folder's name spells (16 hex digits), or false.
static bool parse_generation(const wchar_t* name, u64* generation) {
    u64 g = 0;
    for (u32 i = 0; i < 16; i++) {
        wchar_t c = name[i];
        u32 digit = c >= L'0' && c <= L'9'   ? (u32)(c - L'0')
                    : c >= L'a' && c <= L'f' ? (u32)(c - L'a' + 10)
                    : c >= L'A' && c <= L'F' ? (u32)(c - L'A' + 10)
                                             : 16u;
        if (digit == 16)
            return false;
        g = g << 4 | digit;
    }
    *generation = g;
    return name[16] == 0;
}

static void book_path_of(wchar_t* out, const wchar_t* root, u64 generation) {
    _snwprintf(out, MAX_PATH, L"%s%016llx\\%s", root, (unsigned long long)generation, BOOK_FILE);
    out[MAX_PATH - 1] = 0;
}

// The books of generations other than `generation` under `root`, most recently written first (at most
// CARRY_CANDIDATES). Returns the count.
static u32 find_candidates(const wchar_t* root, u64 generation, BookCandidate* out) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s*", root);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 0;
    u32 count = 0;
    do {
        u64 g;
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !parse_generation(fd.cFileName, &g) ||
            g == generation)
            continue;
        book_path_of(path, root, g);
        WIN32_FILE_ATTRIBUTE_DATA a;
        if (!GetFileAttributesExW(path, GetFileExInfoStandard, &a) ||
            (a.nFileSizeLow <= 16 && !a.nFileSizeHigh))
            continue; // no book, or nothing past its header
        u64 written = (u64)a.ftLastWriteTime.dwHighDateTime << 32 | a.ftLastWriteTime.dwLowDateTime;
        // Insertion into the newest few.
        u32 at = count < CARRY_CANDIDATES ? count++ : CARRY_CANDIDATES;
        for (; at > 0 && out[at - 1].written < written; at--)
            if (at < CARRY_CANDIDATES)
                out[at] = out[at - 1];
        if (at < CARRY_CANDIDATES)
            out[at] = {g, written};
    } while (FindNextFileW(find, &fd));
    FindClose(find);
    return count;
}

// Reads the book of `generation` under `root` into `out` (initialized): its valid records, if its header
// names the generation its folder does (which seeds its records' checks).
static void read_book_of(const wchar_t* root, u64 generation, PipelineBook* out) {
    wchar_t path[MAX_PATH];
    book_path_of(path, root, generation);
    // Another process may own it and append meanwhile: a torn tail ends the records there.
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    usize size = 0;
    u8* data = read_all(f, &size);
    CloseHandle(f);
    if (size > 16 && book_format(data, size, generation))
        book_decode(out, data + 16, size - 16, generation);
    free(data);
}

// Starts the open book, empty and owned (`*f` at the end of its header), from the books of other
// generations under `root`: the most recently written one, then what older ones add (entries of
// identities the newer ones lack: a book written by a short run, or by another copy of the executable,
// holds only part of what the title makes), keeping the entries whose program `keep` accepts (nullptr:
// all). Returns the entries carried over. A failed write (a full disk) closes `*f`: this run records
// nothing more, so that the file stays at its header and the next run carries the book over again.
static u32 carry_over(const wchar_t* root, u64 generation, bool (*keep)(u64 program), HANDLE* f) {
    BookCandidate candidates[CARRY_CANDIDATES];
    u32 count = find_candidates(root, generation, candidates);
    PipelineBook merged;
    book_init(&merged);
    u64 from = 0;
    u32 sources = 0, newest_entries = 0, newest_dropped = 0;
    for (u32 i = 0; i < count; i++) {
        PipelineBook old;
        book_init(&old);
        read_book_of(root, candidates[i].generation, &old);
        u32 dropped = 0;
        u32 added = old.pipelines.count ? book_carry(&merged, &old, keep, &dropped) : 0;
        if (old.pipelines.count && !from) {
            // The newest book with entries names the source in the log, even when none is kept.
            from = candidates[i].generation;
            newest_entries = old.pipelines.count;
            newest_dropped = dropped;
        }
        sources += added != 0;
        book_free(&old);
    }
    if (!from) {
        book_free(&merged);
        return 0;
    }
    u32 entries = merged.pipelines.count + merged.recipes.count;
    if (!entries) {
        LOG_I("gpu",
              "pipeline book: nothing carried over from generation %016llx: none of its %u pipelines has its "
              "program in the code store",
              (unsigned long long)from, newest_entries);
        book_free(&merged);
        return 0;
    }
    usize size = book_encoded_bytes(&merged);
    u8* records = (u8*)malloc(size);
    if (!records) {
        book_free(&merged);
        return 0;
    }
    usize written = book_encode_all(&merged, generation, records);
    book_free(&merged);
    // Read back as any book is: the book in memory is what the file holds.
    AcquireSRWLockExclusive(&g_book.lock);
    book_decode(&g_book.book, records, written, generation);
    entries = g_book.book.pipelines.count;
    u32 recipes = g_book.book.recipes.count;
    ReleaseSRWLockExclusive(&g_book.lock);
    char older[48] = "", left[128] = "";
    if (sources > 1)
        snprintf(older, sizeof(older), " and %u older ones", sources - 1);
    if (newest_dropped)
        snprintf(left, sizeof(left),
                 "; %u of its pipelines left behind (their programs aren't in the code store)",
                 newest_dropped);
    LOG_I("gpu",
          "pipeline book: %u compute and %u graphics pipelines carried over from generation %016llx%s%s",
          entries, recipes, (unsigned long long)from, older, left);
    // One write, so that an interrupted one (only a power loss interrupts it) leaves all root signatures
    // and part of the entries; the title records the rest again as it creates them.
    if (!append(*f, records, written)) {
        LOG_W("gpu",
              "pipeline book: cannot write the pipelines carried over (error %lu); this run records nothing "
              "more, the next one carries them over again",
              GetLastError());
        CloseHandle(*f);
        *f = INVALID_HANDLE_VALUE;
    }
    free(records);
    return entries;
}

void pipeline_book_open(const wchar_t* root, const wchar_t* folder, u64 generation,
                        bool (*keep)(u64 program)) {
    pipeline_book_close();
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", folder, BOOK_FILE);
    path[MAX_PATH - 1] = 0;
    // The first process owns it; a second one running meanwhile reads what it can and adds nothing.
    HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    bool owner = f != INVALID_HANDLE_VALUE;
    if (!owner)
        f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
    AcquireSRWLockExclusive(&g_book.lock);
    book_init(&g_book.book);
    g_book.generation = generation;
    g_book.open = true;
    usize size = 0;
    u8* data = f != INVALID_HANDLE_VALUE ? read_all(f, &size) : nullptr;
    u8 header[16];
    book_header(generation, header);
    usize valid = 0;
    u32 format = book_format(data, size, generation);
    if (format)
        valid = sizeof(header) +
                book_decode(&g_book.book, data + sizeof(header), size - sizeof(header), generation);
    u32 entries = g_book.book.pipelines.count;
    u32 signatures = g_book.book.signatures.count;
    ReleaseSRWLockExclusive(&g_book.lock);
    free(data);
    if (owner && !cut_back(f, valid, header, sizeof(header))) {
        CloseHandle(f);
        f = INVALID_HANDLE_VALUE;
        owner = false;
    }
    if (!owner && f != INVALID_HANDLE_VALUE) {
        CloseHandle(f);
        f = INVALID_HANDLE_VALUE;
    }
    if (owner && root && entries == 0 && signatures == 0)
        entries = carry_over(root, generation, keep, &f);
    g_book.file = f;
    if (valid && valid < size)
        LOG_W("gpu", "pipeline book: a damaged or unfinished tail of %llu bytes cut off",
              (unsigned long long)(size - valid));
    AcquireSRWLockShared(&g_book.lock);
    u32 recipes = g_book.book.recipes.count;
    u32 dispatched = 0;
    for (u32 i = 0; i < g_book.book.pipelines.count; i++)
        dispatched += (g_book.book.pipelines.data[i].flags & BOOK_DISPATCHED) != 0;
    ReleaseSRWLockShared(&g_book.lock);
    LOG_I("gpu", "pipeline book: %u desktop compute (%u of them dispatched) and %u graphics pipelines recorded%s",
          entries, dispatched, recipes, owner ? "" : " (read only: another sludgemu uses this shader cache)");
}

void pipeline_book_close() {
    warm_log_close();
    AcquireSRWLockExclusive(&g_book.file_lock);
    if (g_book.file != INVALID_HANDLE_VALUE)
        CloseHandle(g_book.file);
    g_book.file = INVALID_HANDLE_VALUE;
    ReleaseSRWLockExclusive(&g_book.file_lock);
    AcquireSRWLockExclusive(&g_book.lock);
    if (g_book.open)
        book_free(&g_book.book);
    g_book.open = false;
    ReleaseSRWLockExclusive(&g_book.lock);
}

u32 pipeline_book_driver_ms(u64 identity) {
    AcquireSRWLockShared(&g_book.lock);
    u32 ms = g_book.open ? book_driver_ms(&g_book.book, identity) : 0;
    ReleaseSRWLockShared(&g_book.lock);
    return ms;
}

bool pipeline_book_never_dispatched(u64 identity) {
    AcquireSRWLockShared(&g_book.lock);
    const PipelineBook* book = &g_book.book;
    bool found = false, dispatched = false;
    if (g_book.open && book->index_size) {
        for (u32 slot = home_slot(book, identity); book->index[slot]; slot = (slot + 1) & (book->index_size - 1)) {
            const BookPipeline& p = book->pipelines[book->index[slot] - 1];
            if (p.identity == identity) {
                found = true;
                dispatched |= (p.flags & BOOK_DISPATCHED) != 0;
            }
        }
    }
    ReleaseSRWLockShared(&g_book.lock);
    return found && !dispatched;
}

bool pipeline_book_has_identity(u64 identity) {
    AcquireSRWLockShared(&g_book.lock);
    bool has = g_book.open && has_identity(&g_book.book, identity);
    ReleaseSRWLockShared(&g_book.lock);
    return has;
}

bool pipeline_book_needs_signature(u64 hash, u32 size) {
    if (!size || size > BOOK_SIGNATURE_MAX)
        return false;
    AcquireSRWLockShared(&g_book.lock);
    bool needed = g_book.open && !book_find_signature(&g_book.book, hash);
    ReleaseSRWLockShared(&g_book.lock);
    return needed;
}

bool pipeline_book_would_change(const BookPipeline& p) {
    // Merging into a copy would cost more than asking under the shared lock.
    AcquireSRWLockShared(&g_book.lock);
    bool change = g_book.open && book_merge(&g_book.book, p, true) != BOOK_CHANGE_NONE;
    ReleaseSRWLockShared(&g_book.lock);
    return change;
}

void pipeline_book_note(const BookPipeline& p, const void* blob, u32 blob_size) {
    // One note at a time from merging to writing: the note that adds a root signature writes its record
    // before any other note can write an entry naming it (an entry stored without its signature would
    // never be made before titles start: later notes see nothing new to write).
    AcquireSRWLockExclusive(&g_book.file_lock);
    AcquireSRWLockExclusive(&g_book.lock);
    if (!g_book.open) {
        ReleaseSRWLockExclusive(&g_book.lock);
        ReleaseSRWLockExclusive(&g_book.file_lock);
        return;
    }
    bool new_signature = blob && book_add_signature(&g_book.book, p.signature, blob, blob_size);
    u32 change = book_merge(&g_book.book, p);
    // The record carries the merged entry. Appends from several threads may land out of order, which
    // loses nothing: reading merges an entry's records as this does (flags added, the longest time).
    const BookPipeline* merged = book_find(&g_book.book, p.identity, p.signature);
    BookPipeline entry = merged ? *merged : p;
    u64 seed = g_book.generation;
    ReleaseSRWLockExclusive(&g_book.lock);
    u8* records = nullptr;
    if ((new_signature || change != BOOK_CHANGE_NONE) && g_book.file != INVALID_HANDLE_VALUE) {
        usize size =
            (new_signature ? book_signature_record_bytes(blob_size) : 0) + BOOK_PIPELINE_RECORD_BYTES;
        records = (u8*)malloc(size);
    }
    if (records) {
        usize at = 0;
        if (new_signature)
            at += book_encode_signature(p.signature, blob, blob_size, seed, records);
        at += book_encode_pipeline(entry, seed, records + at);
        // The signature goes with the entry in one write: an entry is never stored without it.
        if (!append(g_book.file, records, at))
            LOG_W_ONCE("gpu", "pipeline book: cannot append (error %lu); later runs know fewer pipelines",
                       GetLastError());
    }
    ReleaseSRWLockExclusive(&g_book.file_lock);
    free(records);
}

bool pipeline_book_recipe_would_change(const BookRecipe& r) {
    AcquireSRWLockShared(&g_book.lock);
    bool change = g_book.open && book_merge_recipe(&g_book.book, r, true) != BOOK_CHANGE_NONE;
    ReleaseSRWLockShared(&g_book.lock);
    return change;
}

bool pipeline_book_has_stage(u64 program, u64 signature) {
    AcquireSRWLockShared(&g_book.lock);
    bool has = g_book.open && book_has_stage(&g_book.book, program, signature);
    ReleaseSRWLockShared(&g_book.lock);
    return has;
}

void pipeline_book_note_recipe(const BookRecipe& r, const void* blob, u32 blob_size) {
    // As pipeline_book_note: the signature's record goes before (in the same write as) any recipe naming it.
    AcquireSRWLockExclusive(&g_book.file_lock);
    AcquireSRWLockExclusive(&g_book.lock);
    if (!g_book.open) {
        ReleaseSRWLockExclusive(&g_book.lock);
        ReleaseSRWLockExclusive(&g_book.file_lock);
        return;
    }
    bool new_signature = blob && book_add_signature(&g_book.book, r.signature, blob, blob_size);
    u32 change = book_merge_recipe(&g_book.book, r);
    const BookRecipe* merged = book_find_recipe(&g_book.book, r.identity, book_recipe_id(r));
    BookRecipe recipe = merged ? *merged : r;
    u64 seed = g_book.generation;
    ReleaseSRWLockExclusive(&g_book.lock);
    u8* records = nullptr;
    if ((new_signature || change != BOOK_CHANGE_NONE) && g_book.file != INVALID_HANDLE_VALUE)
        records = (u8*)malloc((new_signature ? book_signature_record_bytes(blob_size) : 0) +
                              BOOK_RECIPE_RECORD_BYTES);
    if (records) {
        usize at = 0;
        if (new_signature)
            at += book_encode_signature(r.signature, blob, blob_size, seed, records);
        at += book_encode_recipe(recipe, seed, records + at);
        if (!append(g_book.file, records, at))
            LOG_W_ONCE("gpu", "pipeline book: cannot append (error %lu); later runs know fewer pipelines",
                       GetLastError());
    }
    ReleaseSRWLockExclusive(&g_book.file_lock);
    free(records);
}

u32 pipeline_book_recipe_outputs(u64 identity, PipelineOutputs* out, u32 max) {
    AcquireSRWLockShared(&g_book.lock);
    u32 count = g_book.open ? book_recipe_outputs(&g_book.book, identity, out, max) : 0;
    ReleaseSRWLockShared(&g_book.lock);
    return count;
}

const PipelineBook* pipeline_book_hold() {
    AcquireSRWLockShared(&g_book.lock);
    return &g_book.book;
}

void pipeline_book_release() {
    ReleaseSRWLockShared(&g_book.lock);
}

bool warm_log_open(const wchar_t* folder, u64 fingerprint, WarmSet* done) {
    warm_log_close();
    done->ids.clear();
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", folder, WARM_FILE);
    path[MAX_PATH - 1] = 0;
    HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    usize size = 0;
    u8* data = read_all(f, &size);
    WarmSet bad = {};
    Array<u64> flat = {};
    usize valid = data ? warm_log_read(data, size, fingerprint, &bad, done, &flat) : 0;
    free(data);
    warm_set_sort(&bad);
    warm_set_sort(done);
    u8 header[WARM_LOG_HEADER_BYTES];
    warm_log_encode_header(fingerprint, header);
    if (!cut_back(f, valid, header, sizeof(header))) {
        bad.ids.release();
        flat.release();
        CloseHandle(f);
        return false;
    }
    AcquireSRWLockExclusive(&g_book.lock);
    g_book.warm = f;
    g_book.warm_fingerprint = fingerprint;
    g_book.warm_done = bad; // transfer ownership; warm_log_close released the previous set
    g_book.warm_added.clear();
    g_book.warm_flat = flat;
    ReleaseSRWLockExclusive(&g_book.lock);
    return true;
}

static bool warm_flat_has(u64 key) {
    return holds_id(g_book.warm_flat, key);
}

static bool warm_known(u64 id) {
    if (warm_set_has(&g_book.warm_done, id))
        return true;
    // What this process adds: about as many as the title has compute pipelines, each looked up once.
    return holds_id(g_book.warm_added, id);
}

bool warm_log_append(u64 id, WarmOutcome outcome) {
    AcquireSRWLockExclusive(&g_book.lock);
    bool open = g_book.warm != INVALID_HANDLE_VALUE;
    // A refusal is not a failure: it never makes warm_log_is_bad true (the title's process goes on to
    // make the pipeline), so only failures are remembered as known.
    if (open && outcome == WARM_OUTCOME_BAD && !warm_known(id))
        g_book.warm_added.push(id);
    if (open && outcome == WARM_OUTCOME_FLAT && !warm_flat_has(id))
        g_book.warm_flat.push(id);
    if (open && outcome == WARM_OUTCOME_MADE) {
        remove_id(&g_book.warm_done.ids, id);
        remove_id(&g_book.warm_added, id);
    }
    u8 record[WARM_LOG_RECORD_BYTES];
    warm_log_encode(id, outcome, g_book.warm_fingerprint, record);
    ReleaseSRWLockExclusive(&g_book.lock);
    if (!open)
        return false;
    AcquireSRWLockExclusive(&g_book.file_lock);
    bool ok = g_book.warm != INVALID_HANDLE_VALUE && append(g_book.warm, record, sizeof(record));
    ReleaseSRWLockExclusive(&g_book.file_lock);
    return ok;
}

void warm_log_close() {
    AcquireSRWLockExclusive(&g_book.file_lock);
    AcquireSRWLockExclusive(&g_book.lock);
    if (g_book.warm != INVALID_HANDLE_VALUE)
        CloseHandle(g_book.warm);
    g_book.warm = INVALID_HANDLE_VALUE;
    g_book.warm_done.ids.release();
    g_book.warm_added.release();
    g_book.warm_flat.release();
    ReleaseSRWLockExclusive(&g_book.lock);
    ReleaseSRWLockExclusive(&g_book.file_lock);
}

void warm_lists_remove_stale(const wchar_t* folder) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%swarm.*.list", folder);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return;
    do {
        _snwprintf(path, MAX_PATH, L"%s%s", folder, fd.cFileName);
        path[MAX_PATH - 1] = 0;
        DeleteFileW(path);
    } while (FindNextFileW(find, &fd));
    FindClose(find);
}

void warm_log_load_bad(const wchar_t* folder, u64 fingerprint) {
    if (!folder || !folder[0])
        return;
    AcquireSRWLockShared(&g_book.lock);
    bool skip = g_book.warm != INVALID_HANDLE_VALUE || g_book.warm_done.ids.count != 0;
    ReleaseSRWLockShared(&g_book.lock);
    if (skip)
        return;
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", folder, WARM_FILE);
    path[MAX_PATH - 1] = 0;
    // An exclusive hold proves no warmer is running: warm_log_open needs GENERIC_WRITE against our
    // FILE_SHARE_READ, so it would fail while we hold this, and any warmer already running would have
    // made this open fail. Under the hold, every warm.*.list is one an ended run left behind.
    // OPEN_EXISTING: without a warmed.log no warmer ever ran here, so there is nothing to prove.
    HANDLE hold = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hold != INVALID_HANDLE_VALUE) {
        warm_lists_remove_stale(folder);
        CloseHandle(hold);
    }
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    usize size = 0;
    u8* data = read_all(f, &size);
    CloseHandle(f);
    WarmSet loaded = {};
    Array<u64> flat = {};
    if (data)
        warm_log_read(data, size, fingerprint, &loaded, nullptr, &flat);
    free(data);
    warm_set_sort(&loaded);
    AcquireSRWLockExclusive(&g_book.lock);
    if (g_book.warm == INVALID_HANDLE_VALUE && g_book.warm_done.ids.count == 0) {
        g_book.warm_fingerprint = fingerprint;
        for (u32 i = 0; i < loaded.ids.count; i++)
            g_book.warm_done.ids.push(loaded.ids[i]);
        g_book.warm_flat.release();
        g_book.warm_flat = flat;
        flat = {};
    }
    ReleaseSRWLockExclusive(&g_book.lock);
    loaded.ids.release();
    flat.release();
}

bool warm_log_is_bad(u64 id) {
    if (!id)
        return false;
    AcquireSRWLockShared(&g_book.lock);
    bool bad = warm_known(id);
    ReleaseSRWLockShared(&g_book.lock);
    return bad;
}

bool warm_log_is_flat(u64 key) {
    AcquireSRWLockShared(&g_book.lock);
    bool flat = warm_flat_has(key);
    ReleaseSRWLockShared(&g_book.lock);
    return flat;
}

bool warm_log_mark(const wchar_t* folder, u64 fingerprint, u64 id, WarmOutcome outcome) {
    if (!id)
        return false;
    AcquireSRWLockExclusive(&g_book.file_lock);
    AcquireSRWLockShared(&g_book.lock);
    bool need_open = g_book.warm == INVALID_HANDLE_VALUE;
    ReleaseSRWLockShared(&g_book.lock);

    if (need_open && folder && folder[0]) {
        wchar_t path[MAX_PATH];
        _snwprintf(path, MAX_PATH, L"%s%s", folder, WARM_FILE);
        path[MAX_PATH - 1] = 0;
        HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            usize size = 0;
            u8* data = read_all(f, &size);
            WarmSet loaded = {};
            usize valid = data ? warm_log_decode(data, size, fingerprint, &loaded) : 0;
            free(data);
            u8 header[WARM_LOG_HEADER_BYTES];
            warm_log_encode_header(fingerprint, header);
            if (!cut_back(f, valid, header, sizeof(header))) {
                CloseHandle(f);
                f = INVALID_HANDLE_VALUE;
            }
            if (f != INVALID_HANDLE_VALUE) {
                AcquireSRWLockExclusive(&g_book.lock);
                g_book.warm = f;
                g_book.warm_fingerprint = fingerprint;
                for (u32 i = 0; i < loaded.ids.count; i++) {
                    if (!warm_known(loaded.ids[i]))
                        g_book.warm_added.push(loaded.ids[i]);
                }
                ReleaseSRWLockExclusive(&g_book.lock);
            }
            loaded.ids.release();
        }
    }

    AcquireSRWLockExclusive(&g_book.lock);
    bool flat = outcome == WARM_OUTCOME_FLAT;
    bool already = flat ? warm_flat_has(id) : warm_known(id);
    if (!already)
        (flat ? g_book.warm_flat : g_book.warm_added).push(id);
    bool has_file = g_book.warm != INVALID_HANDLE_VALUE;
    u64 fp = has_file ? g_book.warm_fingerprint : fingerprint;
    u8 record[WARM_LOG_RECORD_BYTES];
    warm_log_encode(id, outcome, fp, record);
    bool can_write = has_file && !already;
    ReleaseSRWLockExclusive(&g_book.lock);

    bool ok = has_file && already;
    if (can_write)
        ok = append(g_book.warm, record, sizeof(record));
    ReleaseSRWLockExclusive(&g_book.file_lock);
    return ok;
}
