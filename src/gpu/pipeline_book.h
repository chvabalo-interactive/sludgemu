// The pipeline book: what it takes to make a title's desktop pipelines again without the title,
// kept next to the shader cache's programs (in the same generation folder: the DXIL it refers to lives
// there), so that they can be made before the title starts (gpu/pipeline_warmup.h). A new generation's
// book starts as a copy of the previous one's (pipeline_book_open).
//
// Compiled pipelines are kept in the pipeline store (gpu/pipeline_store.h): making a pipeline once keeps
// it, and making it again later (in any process, on the same driver) is quick. The title creates
// hundreds of compute pipelines at once and its dispatches wait for them, while the largest take the
// driver many seconds each to compile: without them kept, the title stalls for minutes.
//
// One entry per desktop pipeline (the title pipeline's identity and its desktop root signature): the
// compute program's key in the shader cache, whether a dispatch used it, and the longest creation the
// driver took over it (the longest, not the last: a pipeline the driver has cached takes milliseconds,
// and the time that matters is what it costs once the cache is gone, after a driver update). Root
// signatures are stored once each, by the hash of their serialized form.
//
// The file is a log of records, appended to as entries are added or change (an entry's later records
// update it), each record checked, so that a tail torn by an interrupted write ends the log there and
// is cut off by the next run that owns the file. One process at a time owns it (appends); others read.
//
// Graphics pipelines are recipes: one per desktop pipeline a draw used (a console graphics pipeline drawn to
// one set of formats), holding everything its desktop description is built from (gpu/graphics_pipeline.h):
// the programs' keys, the fixed-function state (normalized: equal states are equal bytes), the formats
// drawn to and the desktop root signature. A recipe's ID is a hash of all that, the title pipeline's
// identity (its programs and fixed state) standing for the programs and fixed state: never the translator
// generation, so recipes carry over to new generations as compute entries do. Recorded in the order first
// drawn; the warm-up makes them in that order, after the compute pipelines. A pipeline drawn to one set of
// formats has one root signature: recorded again with another, laid out by a later build, that replaces it.
//
// Drivers keep what they compiled per program and root signature: another pipeline of the same pair takes
// milliseconds, where a large program's first one takes seconds. Of the pipelines a title creates and hasn't
// drawn with, far more than it ever does, the book holds only one for each such pair no other recipe has
// (undrawn recipes); with those made, no first draw waits for a large program's compile.
//
// Also here: the warm log, the entries that failed or hung a helper process for one driver (its
// fingerprint), never tried again for it, and those the driver refused at warm-up, which later warm-ups
// skip for it while the title's process still makes them. What is made for a driver is what the pipeline
// store holds (gpu/pipeline_store.h).

#pragma once

#include "common/array.h"
#include "common/types.h"
#include "gpu/graphics_pipeline.h"

#define BOOK_DISPATCHED 1u // a dispatch used the pipeline

struct BookPipeline {
    u64 identity;  // the title pipeline's identity (its programs)
    u64 signature; // the desktop root signature: book_hash of its serialized form
    u64 program;   // the compute program's key in the shader cache (0: not known yet)
    u32 code_size; // the program's console code size (the shader cache checks it)
    u32 flags;     // BOOK_*
    u32 driver_ms; // the longest desktop pipeline creation measured
    u32 unused;
};

struct BookSignature {
    u64 hash;
    u32 offset; // in PipelineBook::blobs
    u32 size;
};

#define RECIPE_MESH    1u // a mesh pipeline (programs: mesh, pixel); otherwise vertex, pixel
#define RECIPE_UNDRAWN 2u // created, not drawn: its formats are those the title made it for (not in the ID)

// A desktop graphics pipeline a draw used. Its layout is the record's: a change needs BOOK_FORMAT bumped.
struct BookRecipe {
    u64 identity;             // the title pipeline's identity (its programs and fixed state)
    u64 signature;            // the desktop root signature: book_hash of its serialized form
    u64 programs[2];          // the vertex (or mesh) and pixel programs' keys in the shader cache (0: none)
    u32 code_sizes[2];        // their console code sizes (the shader cache checks them)
    u32 flags;                // RECIPE_*
    u32 driver_ms;            // the longest desktop pipeline creation measured
    PipelineOutputs outputs;  // the formats drawn to (as the pipeline's variant is keyed)
    PipelineFixedState fixed; // normalized (pipeline_fixed_normalize)
};

struct PipelineBook {
    Array<BookPipeline> pipelines;
    Array<BookSignature> signatures;
    Array<u8> blobs;
    // Open addressing over `pipelines` by identity: an entry's index + 1, 0 for free slots.
    u32* index;
    u32 index_size; // a power of two, at least twice the pipelines
    Array<BookRecipe> recipes; // in the order first recorded
    // The same over `recipes`, by identity.
    u32* recipe_index;
    u32 recipe_index_size;
    Array<BookRecipe> undrawn; // RECIPE_UNDRAWN ones, in the order recorded
    // The program and root signature pairs of both: open addressing over hashes of them, 0 for free slots.
    u64* stages;
    u32 stage_count;
    u32 stage_slots; // a power of two, at least twice the count
};

u64 book_hash(const void* data, usize size);
// An entry's ID: its identity and signature together.
u64 book_entry_id(const BookPipeline& p);

void book_init(PipelineBook* book);
void book_free(PipelineBook* book);

const BookPipeline* book_find(const PipelineBook* book, u64 identity, u64 signature);
// The longest creation recorded for any entry of the identity (0: none).
u32 book_driver_ms(const PipelineBook* book, u64 identity);
const BookSignature* book_find_signature(const PipelineBook* book, u64 hash);

// A recipe's ID (and its ID in the warm log): a hash of its identity, root signature, formats and flags.
u64 book_recipe_id(const BookRecipe& r);
const BookRecipe* book_find_recipe(const PipelineBook* book, u64 identity, u64 id);
// The formats of up to `max` (at most PIPELINE_BOOK_MAX_OUTPUTS) recipes of the identity (distinct), in
// recording order. Returns the count.
#define PIPELINE_BOOK_MAX_OUTPUTS 8
u32 book_recipe_outputs(const PipelineBook* book, u64 identity, PipelineOutputs* out, u32 max);
// Whether a recipe, drawn or not, has the program with the root signature.
bool book_has_stage(const PipelineBook* book, u64 program, u64 signature);
// Merges `r` into its recipe (the longest time is kept); `r.fixed` must be normalized. An undrawn one is
// added only if one of its programs is in no recipe with its root signature yet. Returns
// BOOK_CHANGE_NEW, BOOK_CHANGE_TIME or BOOK_CHANGE_NONE (without changing anything when `dry_run`).
u32 book_merge_recipe(PipelineBook* book, const BookRecipe& r, bool dry_run = false);

// What merging an entry would change.
enum BookChange : u32 {
    BOOK_CHANGE_NONE = 0,
    BOOK_CHANGE_NEW = 1,     // a new entry
    BOOK_CHANGE_PROGRAM = 2, // its program became known
    BOOK_CHANGE_FLAGS = 4,   // new flags
    BOOK_CHANGE_TIME = 8,    // a longer creation
};
// Merges `p` into its entry: flags are added, the time is the longer one, the program is taken when
// given. Returns what changed (without changing anything when `dry_run`).
u32 book_merge(PipelineBook* book, const BookPipeline& p, bool dry_run = false);
// Adds a root signature; false if known already.
bool book_add_signature(PipelineBook* book, u64 hash, const void* blob, u32 size);

// --- records ---
//
// A record: a kind and the payload's size, the payload, then a check of both seeded with the file's
// seed (the cache generation), so that records of another generation never read as valid.
#define BOOK_PIPELINE_RECORD_BYTES (8 + sizeof(BookPipeline) + 8)
#define BOOK_RECIPE_RECORD_BYTES   (8 + sizeof(BookRecipe) + 8)
#define BOOK_SIGNATURE_MAX         (64u << 10) // serialized root signatures are far smaller

usize book_signature_record_bytes(u32 blob_size);
// Write a record to `out` (sized by the above); return its size.
usize book_encode_pipeline(const BookPipeline& p, u64 seed, u8* out);
usize book_encode_signature(u64 hash, const void* blob, u32 size, u64 seed, u8* out);
usize book_encode_recipe(const BookRecipe& r, u64 seed, u8* out);
// Merges the records in `data` into `book` up to the first that isn't whole and valid. Returns the size
// of the valid records.
usize book_decode(PipelineBook* book, const u8* data, usize size, u64 seed);

// Every root signature, entry and recipe of `book` as records seeded with `seed` (signatures first): how a
// new generation's book starts from an older one's. book_encoded_bytes sizes `out`.
usize book_encoded_bytes(const PipelineBook* book);
usize book_encode_all(const PipelineBook* book, u64 seed, u8* out);

// Adds to `into` (a new generation's book, filled from the newest older book first) the entries of
// `from` of identities `into` has none of yet (a newer book's entries of an identity win: an older one's
// root signature may be one the translator no longer makes), with their root signatures, if `keep`
// accepts their program (nullptr: all; with `keep`, entries of no known program go too). Entries without
// their signature are no use and left out. Recipes go the same way: those of identities `into` has no
// recipe of, if `keep` accepts all their programs. Returns the entries and recipes added; `*dropped`
// counts those refused.
u32 book_carry(PipelineBook* into, const PipelineBook* from, bool (*keep)(u64 program), u32* dropped);

// --- warming ---

// Entries already made for the current driver, or never to be tried again for it.
struct WarmSet {
    Array<u64> ids; // entry IDs, sorted once read (warm_set_sort)
};

void warm_set_sort(WarmSet* set);
bool warm_set_has(const WarmSet* set, u64 id);

// The entries of `book` to make, as indices in the order to make them: entries a dispatch used, with a
// program and a stored root signature, that aren't in `done` (a load waits for them), the longest to
// create first (the long poles start early, the short ones fill in behind them). Entries no dispatch has
// used are left out: titles create far more compute pipelines than they run, so those come after all others.
// `never_dispatched`: those left out instead.
// `out` holds as many as the book has such entries. Returns the count.
u32 book_warm_order(const PipelineBook* book, const WarmSet* done, u32* out, bool never_dispatched = false);
// The recipes of `book` to make, as indices in the order to make them: those with a vertex or mesh
// program and a stored root signature that aren't in `done`, in recording order (the first drawn first:
// what a title draws soon after it starts). `out` holds as many as the book has recipes.
u32 book_recipe_warm_order(const PipelineBook* book, const WarmSet* done, u32* out);
// Runtime replay on the title device: at most capacity drawn recipe indices, longest driver times first.
u32 book_replay_order(const PipelineBook* book, u32* out, u32 capacity);
// The same for the undrawn recipes: indices into `undrawn`. `near_drawn`: only those recorded next to one
// with a program draws used, the nearest first. Titles create the pipelines of a pass or a material together,
// so these are the likeliest to be drawn next.
u32 book_undrawn_warm_order(const PipelineBook* book, const WarmSet* done, u32* out, bool near_drawn);

// The warm log: a header naming the driver (its fingerprint), then fixed-size records of entry IDs with
// what became of them. Only failures and refusals, and what is made after a failure, are recorded: a pipeline
// is made when the pipeline store (gpu/pipeline_store.h) holds it.
enum WarmOutcome : u32 {
    WARM_OUTCOME_MADE = 1, // made after a failure: the failure no longer counts
    // Crashed or hung its helper's compiler: the title's process leaves it alone. The next warm-up tries it
    // once more (a machine out of memory or busy fails innocent pipelines too), never after a second failure.
    WARM_OUTCOME_BAD = 2,
    // The driver returned an error at warm-up (WARM_FAILED, WARM_BAD_SIGNATURE): the title's process may
    // well make it when it is used, with the root signature its programs need now, so it is only kept out
    // of later warm-ups for this driver/generation, never out of the title.
    WARM_OUTCOME_REFUSED = 3,
    // The compute program (its key in place of an entry ID) made a helper's compile go past the commit cap
    // with its branches: it is built flat for this driver/generation (ShaderInfo::cs_flat).
    WARM_OUTCOME_FLAT = 4,
};

#define WARM_LOG_HEADER_BYTES 16
#define WARM_LOG_RECORD_BYTES 24

void warm_log_encode_header(u64 fingerprint, u8* out);
void warm_log_encode(u64 id, WarmOutcome outcome, u64 fingerprint, u8* out);
// Reads the failures (WARM_OUTCOME_BAD) of a warm log into `set`: refusals are no failures and left out.
// Returns the size of its valid part: 0 when the header is missing or names another driver (the log
// starts over for the new driver).
usize warm_log_decode(const u8* data, usize size, u64 fingerprint, WarmSet* set);

// --- files ---
//
// The book file of the open shader cache generation. Opened with the shader cache; every call does
// nothing while it isn't open. Thread safe; appending writes the file, so callers keep it off threads
// titles wait for (background jobs, the warm-up before the title starts).

// Reads `folder`\pipelines.book (cut back to its valid records when this process owns it).
//
// A generation starts with an empty book, while what it records hardly changes from one translator
// build to the next (the title's pipelines, their root signatures, which a dispatch used, how long the
// driver took): when this process owns a book found empty, it starts from the books of other generation
// folders under `root` (the cache root; nullptr: none), the most recently written first, then what older
// ones add (book_carry), keeping the entries whose program `keep` accepts (the code store has it: the
// warm-up can translate it again, gpu/code_store.h; nullptr: all). Entries name programs by key, which
// doesn't depend on the generation. Only the owner carries a book over; a second process reads what the
// owner has written so far. Root signatures are carried as they were: one the translator now makes
// otherwise is refused by the driver in the warm-up (logged, put on the bad list for this generation),
// and the title records its own.
void pipeline_book_open(const wchar_t* root, const wchar_t* folder, u64 generation,
                        bool (*keep)(u64 program));
void pipeline_book_close();

// The longest creation recorded for the identity (0: none).
u32 pipeline_book_driver_ms(u64 identity);
// Whether the book has any compute entry for the identity (cheap: no file access).
bool pipeline_book_has_identity(u64 identity);
// Whether the book has compute entries for the identity and no dispatch used any of them (in all the
// runs the book has seen).
bool pipeline_book_never_dispatched(u64 identity);
// Whether noting the root signature (`size` bytes serialized) would add it: false while the book isn't
// open, or for one too large to store.
bool pipeline_book_needs_signature(u64 hash, u32 size);
// Whether noting `p` would change the book (cheap: no file access).
bool pipeline_book_would_change(const BookPipeline& p);
// Merges `p` (and the root signature `blob`, if given and new) and appends what changed.
void pipeline_book_note(const BookPipeline& p, const void* blob, u32 blob_size);
// The same for recipes (`r.fixed` normalized).
bool pipeline_book_recipe_would_change(const BookRecipe& r);
bool pipeline_book_has_stage(u64 program, u64 signature);
void pipeline_book_note_recipe(const BookRecipe& r, const void* blob, u32 blob_size);
// The formats of up to `max` recipes of the identity (book_recipe_outputs). Returns the count.
u32 pipeline_book_recipe_outputs(u64 identity, PipelineOutputs* out, u32 max);

// The book itself, for reading, while held (others' notes wait meanwhile).
const PipelineBook* pipeline_book_hold();
void pipeline_book_release();

// The warm log of `folder` for the driver `fingerprint`: false if another process owns it (it is warming
// or running the title with this cache). Fills `done` with what failed twice and the refusals it
// holds (sorted): both keep an entry out of this warm-up, while failures alone, a first one too, make
// warm_log_is_bad true. Kept open for the run.
bool warm_log_open(const wchar_t* folder, u64 fingerprint, WarmSet* done);
bool warm_log_append(u64 id, WarmOutcome outcome);
void warm_log_close();
// Loads the failures from `folder`\warmed.log read-only (no-op if warm_log_open already opened it),
// so runs with --no-warm-pipelines can still query warm_log_is_bad. When it can hold warmed.log
// exclusively (no warmer running), it also removes the warm.*.list files ended runs left behind.
void warm_log_load_bad(const wchar_t* folder, u64 fingerprint);
// Removes the warm.*.list files of `folder` (trailing backslash, as from shader_cache_folder) left by
// runs that ended while warming. The caller must hold warmed.log against other warmers (warm_log_open
// succeeded, or an equivalent exclusive hold): then no warmer — and so no helper, which lives only
// under its warmer — is running, and every such list is stale by construction.
void warm_lists_remove_stale(const wchar_t* folder);
// Whether `id` was marked WARM_OUTCOME_BAD, and not made since, for the current driver/generation. A
// refusal is not bad: the title's process makes it (or tries to) as it would without the warm log.
bool warm_log_is_bad(u64 id);
// Whether the compute program `key` was recorded WARM_OUTCOME_FLAT for the current driver/generation.
bool warm_log_is_flat(u64 key);
// Marks `id` as `outcome` (WARM_OUTCOME_BAD or WARM_OUTCOME_FLAT) in memory immediately and appends it to
// `folder`\warmed.log for `fingerprint` (opening the log for append if not already open, without
// discarding loaded entries).
// Returns true if the record was written to disk.
bool warm_log_mark(const wchar_t* folder, u64 fingerprint, u64 id, WarmOutcome outcome);
