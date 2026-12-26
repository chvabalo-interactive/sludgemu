// The pipeline book: records round trip and merge, a torn tail ends the log (and is cut off), records of
// another generation don't count, entries to warm come in the right order, the warm log starts over
// for another driver, and a new generation's book starts from the last ones' (newest first, entries
// whose program is gone left behind).

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "gpu/pipeline_book.h"
#include "test.h"

static BookPipeline entry(u64 identity, u64 signature, u64 program, u32 flags, u32 ms) {
    BookPipeline p = {};
    p.identity = identity;
    p.signature = signature;
    p.program = program;
    p.code_size = (u32)program * 4;
    p.flags = flags;
    p.driver_ms = ms;
    return p;
}

static void test_merge() {
    PipelineBook b;
    book_init(&b);
    CHECK(book_merge(&b, entry(1, 10, 0, BOOK_DISPATCHED, 0)) == BOOK_CHANGE_NEW); // dispatched before built
    CHECK(book_merge(&b, entry(1, 10, 100, 0, 5000), true) == (BOOK_CHANGE_PROGRAM | BOOK_CHANGE_TIME));
    CHECK(book_find(&b, 1, 10)->program == 0); // a dry run changes nothing
    CHECK(book_merge(&b, entry(1, 10, 100, 0, 5000)) == (BOOK_CHANGE_PROGRAM | BOOK_CHANGE_TIME));
    const BookPipeline* p = book_find(&b, 1, 10);
    CHECK(p && p->program == 100 && p->code_size == 400 && p->flags == BOOK_DISPATCHED &&
          p->driver_ms == 5000);
    // A quicker creation (the driver had it cached) keeps the longest; nothing new, nothing to write.
    CHECK(book_merge(&b, entry(1, 10, 100, 0, 3)) == BOOK_CHANGE_NONE);
    CHECK(book_find(&b, 1, 10)->driver_ms == 5000);
    // The same identity with another root signature is another entry; the identity's time is the longest.
    CHECK(book_merge(&b, entry(1, 11, 100, 0, 7000)) == BOOK_CHANGE_NEW);
    CHECK(book_driver_ms(&b, 1) == 7000);
    CHECK(book_driver_ms(&b, 2) == 0);
    // Enough entries to grow the index several times, all still found.
    for (u32 i = 0; i < 2000; i++)
        book_merge(&b, entry(1000 + i * 977, 10, 1 + i, 0, i));
    bool all = true;
    for (u32 i = 0; i < 2000; i++) {
        const BookPipeline* q = book_find(&b, 1000 + i * 977, 10);
        all &= q && q->program == 1 + i && q->driver_ms == i;
    }
    CHECK(all);
    CHECK(book_find(&b, 1, 10)->driver_ms == 5000);
    book_free(&b);
}

static void test_records() {
    const u64 gen = 0x1234567890ull;
    u8 blob[100];
    for (u32 i = 0; i < sizeof(blob); i++)
        blob[i] = (u8)(i * 3);
    u8 data[4096];
    usize size = 0;
    size += book_encode_signature(77, blob, sizeof(blob), gen, data + size);
    size += book_encode_pipeline(entry(5, 77, 50, 0, 1200), gen, data + size);
    size += book_encode_pipeline(entry(6, 77, 60, 0, 30), gen, data + size);
    size += book_encode_pipeline(entry(5, 77, 50, BOOK_DISPATCHED, 0), gen, data + size); // an update
    usize whole = size;

    PipelineBook b;
    book_init(&b);
    CHECK(book_decode(&b, data, size, gen) == whole);
    CHECK(b.pipelines.count == 2);
    const BookPipeline* p = book_find(&b, 5, 77);
    CHECK(p && p->flags == BOOK_DISPATCHED && p->driver_ms == 1200 && p->program == 50);
    const BookSignature* s = book_find_signature(&b, 77);
    CHECK(s && s->size == sizeof(blob) && memcmp(b.blobs.data + s->offset, blob, sizeof(blob)) == 0);
    book_free(&b);

    // A torn tail: every cut ends the log at the last whole record.
    usize ends[] = {book_signature_record_bytes(sizeof(blob)),
                    book_signature_record_bytes(sizeof(blob)) + BOOK_PIPELINE_RECORD_BYTES};
    for (usize cut = 1; cut < 40; cut += 3) {
        book_init(&b);
        usize valid = book_decode(&b, data, whole - cut, gen);
        CHECK(valid == ends[0] + 2 * BOOK_PIPELINE_RECORD_BYTES);
        book_free(&b);
    }
    book_init(&b);
    CHECK(book_decode(&b, data, ends[1] - 5, gen) == ends[0]);
    CHECK(b.pipelines.count == 0 && b.signatures.count == 1);
    book_free(&b);
    // A flipped byte inside a record ends the log before it.
    data[ends[0] + 20] ^= 0x40;
    book_init(&b);
    CHECK(book_decode(&b, data, whole, gen) == ends[0]);
    book_free(&b);
    data[ends[0] + 20] ^= 0x40;
    // Another generation's records are not valid.
    book_init(&b);
    CHECK(book_decode(&b, data, whole, gen + 1) == 0);
    CHECK(b.pipelines.count == 0);
    book_free(&b);
}

static void test_warm_order() {
    PipelineBook b;
    book_init(&b);
    u8 blob[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    book_add_signature(&b, 10, blob, sizeof(blob));
    book_merge(&b, entry(1, 10, 101, 0, 50));                 // 0: no dispatch used it: never warmed
    book_merge(&b, entry(2, 10, 102, 0, 9000));               // 1: the longest, but not dispatched either
    book_merge(&b, entry(3, 10, 103, BOOK_DISPATCHED, 20));   // 2: dispatched, short
    book_merge(&b, entry(4, 10, 0, BOOK_DISPATCHED, 0));      // 3: no program yet: skipped
    book_merge(&b, entry(5, 99, 105, BOOK_DISPATCHED, 99999)); // 4: its signature isn't stored: skipped
    book_merge(&b, entry(6, 10, 106, BOOK_DISPATCHED, 4000)); // 5: dispatched, long: first
    book_merge(&b, entry(7, 10, 107, BOOK_DISPATCHED, 20));   // 6: tied with 2, recorded later
    book_merge(&b, entry(8, 10, 108, BOOK_DISPATCHED, 700));  // 7: dispatched, made already for this driver

    WarmSet done = {};
    done.ids.push(book_entry_id(*book_find(&b, 8, 10)));
    warm_set_sort(&done);
    u32 order[16];
    u32 n = book_warm_order(&b, &done, order);
    // Only dispatched entries, longest first: the undispatched ones would hold the title's start for
    // compiles it may never need.
    u32 expected[] = {5, 2, 6};
    CHECK(n == ARRAY_COUNT(expected));
    CHECK(n == ARRAY_COUNT(expected) && memcmp(order, expected, sizeof(expected)) == 0);
    // Asked for the others: only those, longest first.
    u32 rest[] = {1, 0};
    n = book_warm_order(&b, &done, order, true);
    CHECK(n == ARRAY_COUNT(rest) && memcmp(order, rest, sizeof(rest)) == 0);
    done.ids.release();
    book_free(&b);
}

static void test_warm_log() {
    const u64 driver_a = 0xAAAA, driver_b = 0xBBBB;
    u8 data[WARM_LOG_HEADER_BYTES + 3 * WARM_LOG_RECORD_BYTES];
    warm_log_encode_header(driver_a, data);
    warm_log_encode(111, WARM_OUTCOME_MADE, driver_a, data + 16);
    warm_log_encode(222, WARM_OUTCOME_BAD, driver_a, data + 16 + 24);
    warm_log_encode(333, WARM_OUTCOME_BAD, driver_a, data + 16 + 48);

    // Failures are read; records of made pipelines (from before the pipeline store) are skipped.
    WarmSet set = {};
    CHECK(warm_log_decode(data, sizeof(data), driver_a, &set) == sizeof(data));
    warm_set_sort(&set);
    CHECK(!warm_set_has(&set, 111) && warm_set_has(&set, 222) && warm_set_has(&set, 333));
    CHECK(!warm_set_has(&set, 444));
    set.ids.release();
    // Torn: the last record cut short.
    CHECK(warm_log_decode(data, sizeof(data) - 3, driver_a, &set) == 16 + 48);
    CHECK(set.ids.count == 1);
    set.ids.release();
    // Another driver: nothing counts, everything is made again.
    CHECK(warm_log_decode(data, sizeof(data), driver_b, &set) == 0);
    CHECK(set.ids.count == 0);
    set.ids.release();
}

// A whole book re-encoded for another generation: every entry and signature as it was, readable only
// with the new seed.
static void test_encode_all() {
    const u64 old_gen = 0x0A, new_gen = 0x0B;
    PipelineBook old;
    book_init(&old);
    u8 blob_a[50], blob_b[700];
    for (u32 i = 0; i < sizeof(blob_a); i++)
        blob_a[i] = (u8)(i + 1);
    for (u32 i = 0; i < sizeof(blob_b); i++)
        blob_b[i] = (u8)(i * 5);
    book_add_signature(&old, 10, blob_a, sizeof(blob_a));
    book_add_signature(&old, 20, blob_b, sizeof(blob_b));
    book_merge(&old, entry(1, 10, 101, BOOK_DISPATCHED, 9000));
    book_merge(&old, entry(2, 20, 102, 0, 30));
    book_merge(&old, entry(3, 10, 0, BOOK_DISPATCHED, 0)); // no program known yet
    book_merge(&old, entry(1, 20, 101, 0, 400));           // same identity, other signature

    usize size = book_encoded_bytes(&old);
    u8* data = (u8*)malloc(size);
    CHECK(book_encode_all(&old, new_gen, data) == size);
    PipelineBook b;
    book_init(&b);
    CHECK(book_decode(&b, data, size, new_gen) == size);
    CHECK(b.pipelines.count == old.pipelines.count && b.signatures.count == 2);
    bool same = true;
    for (u32 i = 0; i < old.pipelines.count; i++) {
        const BookPipeline& o = old.pipelines[i];
        const BookPipeline* n = book_find(&b, o.identity, o.signature);
        same &= n && n->program == o.program && n->code_size == o.code_size && n->flags == o.flags &&
                n->driver_ms == o.driver_ms;
    }
    CHECK(same);
    const BookSignature* sa = book_find_signature(&b, 10);
    const BookSignature* sb = book_find_signature(&b, 20);
    CHECK(sa && sa->size == sizeof(blob_a) && memcmp(b.blobs.data + sa->offset, blob_a, sizeof(blob_a)) == 0);
    CHECK(sb && sb->size == sizeof(blob_b) && memcmp(b.blobs.data + sb->offset, blob_b, sizeof(blob_b)) == 0);
    book_free(&b);
    // Not with the old generation's seed.
    book_init(&b);
    CHECK(book_decode(&b, data, size, old_gen) == 0);
    book_free(&b);
    free(data);
    // An empty book encodes to nothing.
    book_free(&old);
    book_init(&old);
    CHECK(book_encoded_bytes(&old) == 0);
    book_free(&old);
}

static bool keep_not_22(u64 program) {
    return program != 22;
}

// Carrying a book's entries into a new one: identities the new book has win, an identity's signature
// variants go together, `keep` filters by program (and drops entries of no known program), entries
// without their signature stay behind.
static void test_book_carry() {
    u8 blob_a[20], blob_b[30], blob_c[40];
    memset(blob_a, 1, sizeof(blob_a));
    memset(blob_b, 2, sizeof(blob_b));
    memset(blob_c, 3, sizeof(blob_c));
    PipelineBook newer, older, into;
    book_init(&newer);
    book_init(&older);
    book_init(&into);
    book_add_signature(&newer, 10, blob_a, sizeof(blob_a));
    book_merge(&newer, entry(1, 10, 11, BOOK_DISPATCHED, 900));
    book_add_signature(&older, 20, blob_b, sizeof(blob_b));
    book_add_signature(&older, 30, blob_c, sizeof(blob_c));
    book_merge(&older, entry(1, 20, 11, 0, 5000)); // identity 1 again, an older root signature
    book_merge(&older, entry(2, 20, 22, 0, 40));   // refused by keep
    book_merge(&older, entry(3, 20, 33, 0, 70));   // identity 3, two signature variants
    book_merge(&older, entry(3, 30, 33, 0, 80));
    book_merge(&older, entry(4, 30, 0, BOOK_DISPATCHED, 0)); // no program known
    book_merge(&older, entry(5, 99, 55, 0, 10));             // its signature missing

    u32 dropped = 7;
    CHECK(book_carry(&into, &newer, keep_not_22, &dropped) == 1 && dropped == 0);
    CHECK(book_carry(&into, &older, keep_not_22, &dropped) == 2 && dropped == 2);
    CHECK(into.pipelines.count == 3);
    const BookPipeline* p1 = book_find(&into, 1, 10);
    CHECK(p1 && p1->program == 11 && p1->flags == BOOK_DISPATCHED && p1->driver_ms == 900);
    CHECK(!book_find(&into, 1, 20) && !book_find(&into, 2, 20) && !book_find(&into, 4, 30) &&
          !book_find(&into, 5, 99));
    CHECK(book_find(&into, 3, 20) && book_find(&into, 3, 30) && book_find(&into, 3, 30)->driver_ms == 80);
    CHECK(into.signatures.count == 3 && !book_find_signature(&into, 99));
    const BookSignature* sc = book_find_signature(&into, 30);
    CHECK(sc && sc->size == sizeof(blob_c) &&
          memcmp(into.blobs.data + sc->offset, blob_c, sizeof(blob_c)) == 0);
    // Carried again: nothing new.
    CHECK(book_carry(&into, &older, keep_not_22, &dropped) == 0);
    book_free(&into);

    // Without a filter everything with its signature goes, entries of no known program too.
    book_init(&into);
    CHECK(book_carry(&into, &older, nullptr, &dropped) == 5 && dropped == 0);
    CHECK(book_find(&into, 2, 20) && book_find(&into, 4, 30) && book_find(&into, 1, 20));
    book_free(&into);
    book_free(&newer);
    book_free(&older);
}

static void remove_folder(const wchar_t* dir) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s*", dir);
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                continue;
            _snwprintf(path, MAX_PATH, L"%s%s", dir, fd.cFileName);
            DeleteFileW(path);
        } while (FindNextFileW(find, &fd));
        FindClose(find);
    }
    RemoveDirectoryW(dir);
}

static void append_bytes(const wchar_t* path, const void* data, u32 size) {
    HANDLE f = CreateFileW(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    DWORD n = 0;
    WriteFile(f, data, size, &n, nullptr);
    CloseHandle(f);
}

// The files: notes survive a reopen, a torn tail is cut off and appends continue after the last good
// record, and the warm log starts over for another driver.
static void test_files() {
    wchar_t temp[MAX_PATH], folder[MAX_PATH], book_path[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(folder, MAX_PATH, L"%ssludgemu_book_test_%lu\\", temp, GetCurrentProcessId());
    remove_folder(folder);
    CHECK(CreateDirectoryW(folder, nullptr));
    _snwprintf(book_path, MAX_PATH, L"%spipelines.book", folder);
    const u64 gen = 0x5150;
    u8 blob[40] = {9, 8, 7};

    pipeline_book_open(nullptr, folder, gen, nullptr);
    BookPipeline a = entry(1, book_hash(blob, sizeof(blob)), 11, 0, 2500);
    CHECK(pipeline_book_would_change(a));
    CHECK(pipeline_book_needs_signature(a.signature, sizeof(blob)));
    pipeline_book_note(a, blob, sizeof(blob));
    CHECK(!pipeline_book_would_change(a));
    CHECK(!pipeline_book_needs_signature(a.signature, sizeof(blob)));
    BookPipeline dispatched = a;
    dispatched.flags = BOOK_DISPATCHED;
    dispatched.driver_ms = 0;
    pipeline_book_note(dispatched, nullptr, 0);
    pipeline_book_close();

    pipeline_book_open(nullptr, folder, gen, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500);
    const PipelineBook* b = pipeline_book_hold();
    const BookPipeline* p = book_find(b, 1, a.signature);
    CHECK(p && p->flags == BOOK_DISPATCHED && p->program == 11);
    pipeline_book_release();
    pipeline_book_close();

    u8 junk[30];
    memset(junk, 0x5A, sizeof(junk));
    append_bytes(book_path, junk, sizeof(junk)); // an interrupted append
    pipeline_book_open(nullptr, folder, gen, nullptr);
    pipeline_book_note(entry(2, a.signature, 22, 0, 40), nullptr, 0);
    pipeline_book_close();
    pipeline_book_open(nullptr, folder, gen, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500 && pipeline_book_driver_ms(2) == 40);
    pipeline_book_close();
    // Another generation: the book starts over.
    pipeline_book_open(nullptr, folder, gen + 1, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 0);
    CHECK(!pipeline_book_needs_signature(1, BOOK_SIGNATURE_MAX + 1)); // too large to store
    pipeline_book_close();
    CHECK(!pipeline_book_needs_signature(1, sizeof(blob))); // no book open: nothing to note

    WarmSet done = {};
    CHECK(warm_log_open(folder, 0xD1, &done));
    CHECK(done.ids.count == 0);
    CHECK(warm_log_append(500, WARM_OUTCOME_MADE));
    CHECK(warm_log_append(501, WARM_OUTCOME_BAD));
    warm_log_close();
    // A failure keeps the title from making it, and the warm-up tries it once more.
    CHECK(warm_log_open(folder, 0xD1, &done));
    CHECK(done.ids.count == 0 && !warm_log_is_bad(500) && warm_log_is_bad(501));
    CHECK(warm_log_append(501, WARM_OUTCOME_BAD));
    CHECK(warm_log_append(502, WARM_OUTCOME_BAD));
    CHECK(warm_log_append(503, WARM_OUTCOME_BAD));
    warm_log_close();
    // Failed again: never again. Made the second time: as if it had never failed.
    CHECK(warm_log_open(folder, 0xD1, &done));
    CHECK(done.ids.count == 1 && warm_set_has(&done, 501));
    CHECK(warm_log_is_bad(501) && warm_log_is_bad(502) && warm_log_is_bad(503));
    CHECK(warm_log_append(502, WARM_OUTCOME_MADE));
    CHECK(warm_log_is_bad(501) && !warm_log_is_bad(502) && warm_log_is_bad(503));
    warm_log_close();
    CHECK(warm_log_open(folder, 0xD1, &done));
    CHECK(done.ids.count == 1 && warm_set_has(&done, 501));
    CHECK(warm_log_is_bad(501) && !warm_log_is_bad(502) && warm_log_is_bad(503));
    CHECK(warm_log_append(502, WARM_OUTCOME_BAD)); // counted anew
    warm_log_close();
    CHECK(warm_log_open(folder, 0xD1, &done));
    CHECK(!warm_set_has(&done, 502) && warm_log_is_bad(502));
    warm_log_close();
    warm_log_load_bad(folder, 0xD1); // the same for runs without a warm-up
    CHECK(warm_log_is_bad(501) && warm_log_is_bad(502) && warm_log_is_bad(503) && !warm_log_is_bad(500));
    warm_log_close();
    done.ids.release();
    // Another process holding it (warming, or running a title with this cache): refused.
    wchar_t warm_path[MAX_PATH];
    _snwprintf(warm_path, MAX_PATH, L"%swarmed.log", folder);
    HANDLE held = CreateFileW(warm_path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, 0, nullptr);
    CHECK(held != INVALID_HANDLE_VALUE);
    CHECK(!warm_log_open(folder, 0xD1, &done));
    CloseHandle(held);
    CHECK(warm_log_open(folder, 0xD2, &done)); // a driver update: everything again
    CHECK(done.ids.count == 0);
    warm_log_close();
    CHECK(warm_log_open(folder, 0xD1, &done)); // and the old driver's log is gone
    CHECK(done.ids.count == 0);
    warm_log_close();
    done.ids.release();
    remove_folder(folder);
}

// Dates a file's last write `seconds` back (carrying over picks the most recently written book).
static void set_written_ago(const wchar_t* path, u64 seconds) {
    HANDLE h =
        CreateFileW(path, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    if (h == INVALID_HANDLE_VALUE)
        return;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    u64 t = (((u64)now.dwHighDateTime << 32) | now.dwLowDateTime) - seconds * 10000000ull;
    FILETIME then = {(DWORD)t, (DWORD)(t >> 32)};
    CHECK(SetFileTime(h, nullptr, nullptr, &then));
    CloseHandle(h);
}

// Flips a byte of a file at `at`.
static void flip_byte(const wchar_t* path, u32 at) {
    HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    if (f == INVALID_HANDLE_VALUE)
        return;
    LARGE_INTEGER pos;
    pos.QuadPart = at;
    u8 byte = 0;
    DWORD n = 0;
    CHECK(SetFilePointerEx(f, pos, nullptr, FILE_BEGIN) && ReadFile(f, &byte, 1, &n, nullptr) && n == 1);
    byte ^= 0x40;
    CHECK(SetFilePointerEx(f, pos, nullptr, FILE_BEGIN) && WriteFile(f, &byte, 1, &n, nullptr) && n == 1);
    CloseHandle(f);
}

static void generation_folder(wchar_t* out, const wchar_t* root, u64 generation) {
    _snwprintf(out, MAX_PATH, L"%s%016llx\\", root, (unsigned long long)generation);
}

static void book_file(wchar_t* out, const wchar_t* root, u64 generation) {
    _snwprintf(out, MAX_PATH, L"%s%016llx\\pipelines.book", root, (unsigned long long)generation);
}

// A new generation's empty book starts from the most recently written book with entries of another
// generation: entries and signatures as they were, written with the new seed (they stay when the old
// generation goes); books naming another generation than their folder, empty books and books another
// process owns the new one of are not carried over.
static void test_carry_over() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], folder[MAX_PATH], path[MAX_PATH], other[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_carry_test_%lu\\", temp, GetCurrentProcessId());
    const u64 gen_a = 0x00000000000000A1ull, gen_b = 0x00000000000000B2ull, gen_c = 0x00000000000000C3ull,
              gen_d = 0x00000000000000D4ull, gen_e = 0x00000000000000E5ull, gen_f = 0x00000000000000F6ull,
              gen_g = 0x0000000000000107ull, gen_h = 0x0000000000000118ull, gen_i = 0x0000000000000129ull;
    u64 gens[] = {gen_a, gen_b, gen_c, gen_d, gen_e, gen_f, gen_g, gen_h, gen_i};
    for (u32 i = 0; i < ARRAY_COUNT(gens); i++) {
        generation_folder(folder, root, gens[i]);
        remove_folder(folder);
    }
    RemoveDirectoryW(root);
    CHECK(CreateDirectoryW(root, nullptr));
    for (u32 i = 0; i < ARRAY_COUNT(gens); i++) {
        generation_folder(folder, root, gens[i]);
        CHECK(CreateDirectoryW(folder, nullptr));
    }
    u8 blob[40] = {4, 5, 6};
    u64 sig = book_hash(blob, sizeof(blob));

    // Generation A: two entries.
    generation_folder(folder, root, gen_a);
    pipeline_book_open(root, folder, gen_a, nullptr);
    pipeline_book_note(entry(1, sig, 11, BOOK_DISPATCHED, 2500), blob, sizeof(blob));
    pipeline_book_note(entry(2, sig, 22, 0, 40), nullptr, 0);
    pipeline_book_close();
    // Generation B: an empty book, written after A's (not a source: nothing to carry).
    generation_folder(folder, root, gen_b);
    pipeline_book_open(nullptr, folder, gen_b, nullptr);
    pipeline_book_close();
    book_file(path, root, gen_a);
    set_written_ago(path, 120);
    // C's folder holds a copy of A's book, written last: its header names A, not C, so it's no source.
    book_file(other, root, gen_c);
    CHECK(CopyFileW(path, other, FALSE));
    set_written_ago(other, 10);

    // Generation D starts from A's.
    generation_folder(folder, root, gen_d);
    pipeline_book_open(root, folder, gen_d, nullptr);
    const PipelineBook* b = pipeline_book_hold();
    CHECK(b->pipelines.count == 2 && b->signatures.count == 1);
    const BookPipeline* p1 = book_find(b, 1, sig);
    const BookPipeline* p2 = book_find(b, 2, sig);
    CHECK(p1 && p1->program == 11 && p1->code_size == 44 && p1->flags == BOOK_DISPATCHED &&
          p1->driver_ms == 2500);
    CHECK(p2 && p2->program == 22 && p2->flags == 0 && p2->driver_ms == 40);
    const BookSignature* s = book_find_signature(b, sig);
    CHECK(s && s->size == sizeof(blob) && memcmp(b->blobs.data + s->offset, blob, sizeof(blob)) == 0);
    pipeline_book_release();
    pipeline_book_note(entry(3, sig, 33, 0, 70), nullptr, 0); // D goes on from there
    pipeline_book_close();
    // Written to D's own book: still there with A gone.
    generation_folder(other, root, gen_a);
    remove_folder(other);
    pipeline_book_open(root, folder, gen_d, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500 && pipeline_book_driver_ms(2) == 40 &&
          pipeline_book_driver_ms(3) == 70);
    pipeline_book_close();

    // E: the most recently written source now is D (C still names another generation).
    book_file(path, root, gen_d);
    set_written_ago(path, 5);
    generation_folder(folder, root, gen_e);
    pipeline_book_open(root, folder, gen_e, nullptr);
    CHECK(pipeline_book_driver_ms(3) == 70);
    pipeline_book_close();

    // F's book owned by another process (opened for writing): read only, nothing carried over.
    book_file(path, root, gen_f);
    HANDLE held = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(held != INVALID_HANDLE_VALUE);
    generation_folder(folder, root, gen_f);
    pipeline_book_open(root, folder, gen_f, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 0);
    pipeline_book_close();
    CloseHandle(held);
    // Once it's free, F starts from E's (the most recently written now).
    pipeline_book_open(root, folder, gen_f, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500 && pipeline_book_driver_ms(3) == 70);
    pipeline_book_close();

    // G: a short run's book with identity 7 and identity 1 under another root signature; I: a book whose
    // first record is damaged, written last. H starts from G, then takes from the older books what G
    // lacks (identity 3; identity 2's program is gone; identity 1 is G's), and nothing from I.
    u8 blob2[24] = {1, 2, 3};
    u64 sig2 = book_hash(blob2, sizeof(blob2));
    generation_folder(folder, root, gen_g);
    pipeline_book_open(nullptr, folder, gen_g, nullptr);
    pipeline_book_note(entry(7, sig2, 77, 0, 300), blob2, sizeof(blob2));
    pipeline_book_note(entry(1, sig2, 11, 0, 20), nullptr, 0);
    pipeline_book_close();
    generation_folder(folder, root, gen_i);
    pipeline_book_open(nullptr, folder, gen_i, nullptr);
    pipeline_book_note(entry(8, sig2, 88, 0, 1), blob2, sizeof(blob2));
    pipeline_book_close();
    book_file(path, root, gen_i);
    flip_byte(path, 16 + 8 + 2); // in the first record's payload
    const u64 ages[][2] = {{gen_d, 100}, {gen_e, 30}, {gen_f, 90}, {gen_g, 20}, {gen_i, 5}};
    for (u32 i = 0; i < ARRAY_COUNT(ages); i++) {
        book_file(path, root, ages[i][0]);
        set_written_ago(path, ages[i][1]);
    }
    generation_folder(folder, root, gen_h);
    pipeline_book_open(root, folder, gen_h, keep_not_22);
    b = pipeline_book_hold();
    CHECK(b->pipelines.count == 3 && b->signatures.count == 2);
    CHECK(book_find(b, 7, sig2) && book_find(b, 1, sig2) && book_find(b, 3, sig));
    CHECK(!book_find(b, 1, sig) && !book_find(b, 2, sig) && !book_find(b, 8, sig2));
    pipeline_book_release();
    pipeline_book_close();
    // Read back from H's own file with H's seed.
    pipeline_book_open(nullptr, folder, gen_h, nullptr);
    CHECK(pipeline_book_driver_ms(7) == 300 && pipeline_book_driver_ms(3) == 70 &&
          pipeline_book_driver_ms(2) == 0);
    pipeline_book_close();

    for (u32 i = 0; i < ARRAY_COUNT(gens); i++) {
        generation_folder(folder, root, gens[i]);
        remove_folder(folder);
    }
    RemoveDirectoryW(root);
}

// --- graphics recipes ---

static BookRecipe recipe(u64 identity, u64 signature, u64 vs, u64 ps, u8 rt_format, u32 ms) {
    BookRecipe r;
    memset(&r, 0, sizeof(r));
    r.identity = identity;
    r.signature = signature;
    r.programs[0] = vs;
    r.programs[1] = ps;
    r.code_sizes[0] = (u32)vs * 4;
    r.code_sizes[1] = (u32)ps * 4;
    r.driver_ms = ms;
    r.outputs.render_target_count = 1;
    r.outputs.render_target_formats[0] = rt_format;
    r.outputs.depth_format = 40; // D32_FLOAT
    r.outputs.sample_count = 1;
    PipelineFixedState f;
    memset(&f, 0, sizeof(f));
    f.blend.RenderTarget[0].BlendEnable = TRUE;
    f.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    f.blend.RenderTarget[0].RenderTargetWriteMask = 0xF;
    f.rasterizer.CullMode = D3D12_CULL_MODE_BACK;
    f.depth_stencil.DepthEnable = TRUE;
    f.sample_mask = ~0u;
    f.topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    f.element_count = 2;
    f.elements[0] = {0, 0, 2};
    f.elements[1] = {1, 12, 28};
    f.element_per_instance[1] = true;
    f.element_step_rate[1] = 1;
    pipeline_fixed_normalize(f, &r.fixed);
    return r;
}

// An undrawn recipe: one a title created and no draw used.
static BookRecipe undrawn(u64 identity, u64 signature, u64 first, u64 pixel) {
    BookRecipe r = recipe(identity, signature, first, pixel, 28, 0);
    r.flags |= RECIPE_UNDRAWN;
    return r;
}

// Undrawn recipes: kept only for program and root signature pairs no other recipe has, apart from the drawn
// ones, and round tripped and carried with them.
static void test_undrawn_recipes() {
    PipelineBook b;
    book_init(&b);
    u8 blob[32] = {5, 4, 3};
    book_add_signature(&b, 10, blob, sizeof(blob));
    BookRecipe drawn = recipe(1, 10, 100, 200, 28, 300);
    CHECK(book_merge_recipe(&b, drawn) == BOOK_CHANGE_NEW);
    CHECK(book_has_stage(&b, 100, 10) && book_has_stage(&b, 200, 10));
    CHECK(!book_has_stage(&b, 100, 11) && !book_has_stage(&b, 101, 10));
    // Both programs in a drawn recipe with the root signature: nothing to add. One new, or both with
    // another signature: added, once.
    CHECK(book_merge_recipe(&b, undrawn(2, 10, 100, 200)) == BOOK_CHANGE_NONE);
    BookRecipe pixel = undrawn(3, 10, 100, 201);
    CHECK(book_merge_recipe(&b, pixel, true) == BOOK_CHANGE_NEW && !b.undrawn.count);
    CHECK(book_merge_recipe(&b, pixel) == BOOK_CHANGE_NEW);
    CHECK(book_merge_recipe(&b, undrawn(4, 10, 100, 201)) == BOOK_CHANGE_NONE);
    CHECK(book_merge_recipe(&b, undrawn(5, 11, 100, 200)) == BOOK_CHANGE_NEW);
    CHECK(book_merge_recipe(&b, undrawn(6, 10, 102, 0)) == BOOK_CHANGE_NEW); // no pixel program
    CHECK(b.recipes.count == 1 && b.undrawn.count == 3);
    // Apart from the drawn ones, whose formats are built ahead in play.
    PipelineOutputs outs[PIPELINE_BOOK_MAX_OUTPUTS];
    CHECK(book_recipe_outputs(&b, 3, outs, PIPELINE_BOOK_MAX_OUTPUTS) == 0);
    // The same pipeline once drawn: the same ID, a recipe of its own.
    BookRecipe then = recipe(3, 10, 100, 201, 28, 7);
    CHECK(book_recipe_id(then) == book_recipe_id(pixel));
    CHECK(book_merge_recipe(&b, then) == BOOK_CHANGE_NEW && b.recipes.count == 2);

    WarmSet done = {};
    u32 order[8];
    u32 expected[] = {0, 2}; // 1: its signature isn't stored
    CHECK(book_undrawn_warm_order(&b, &done, order, false) == 2 &&
          memcmp(order, expected, sizeof(expected)) == 0);
    CHECK(book_recipe_warm_order(&b, &done, order) == 2);

    // Written and read back, then carried to another generation's book, but for what that one has.
    const u64 gen = 0x78;
    usize bytes = book_encoded_bytes(&b);
    u8* data = (u8*)malloc(bytes);
    CHECK(book_encode_all(&b, gen, data) == bytes);
    PipelineBook c;
    book_init(&c);
    CHECK(book_decode(&c, data, bytes, gen) == bytes);
    CHECK(c.recipes.count == 2 && c.undrawn.count == 2); // 201's pair has a drawn recipe now
    free(data);
    PipelineBook into;
    book_init(&into);
    u32 dropped = 0;
    CHECK(book_carry(&into, &c, nullptr, &dropped) == 3 && !dropped);
    CHECK(into.recipes.count == 2 && into.undrawn.count == 1 && into.undrawn[0].programs[0] == 102);
    book_free(&into);
    book_free(&c);

    // Enough to grow the set of pairs several times.
    for (u32 i = 0; i < 1500; i++)
        book_merge_recipe(&b, undrawn(1000 + i, 10, 5000 + i, 9000 + i));
    bool all = true;
    for (u32 i = 0; i < 1500; i++)
        all &= book_has_stage(&b, 5000 + i, 10) && book_has_stage(&b, 9000 + i, 10);
    CHECK(all && !book_has_stage(&b, 5000 + 1500, 10));
    // Next to drawn ones: 201's pair was drawn (index 0), so what follows it is near, the nearest first. One
    // of two programs drawn at index 1000: itself, then those to either side. All drawn at 1200: not itself.
    u32* near_drawn = (u32*)malloc(b.undrawn.count * sizeof(u32));
    CHECK(book_undrawn_warm_order(&b, &done, near_drawn, true) == 15);
    CHECK(near_drawn[0] == 2 && near_drawn[14] == 16);
    const BookRecipe half = b.undrawn[1000], whole = b.undrawn[1200];
    book_merge_recipe(&b, recipe(8001, 10, half.programs[0], 201, 28, 0));
    CHECK(book_undrawn_warm_order(&b, &done, near_drawn, true) == 15 + 33);
    CHECK(near_drawn[0] == 1000 && near_drawn[1] == 999 && near_drawn[2] == 1001);
    book_merge_recipe(&b, recipe(8002, 10, whole.programs[0], whole.programs[1], 28, 0));
    CHECK(book_undrawn_warm_order(&b, &done, near_drawn, true) == 15 + 33 + 32);
    free(near_drawn);
    book_free(&b);
}

// Recipes: keyed by content (formats, signature, flags), the longest time kept, found by identity in
// recording order, round tripped through records whole, and ordered for warming in recording order.
static void test_recipes() {
    PipelineBook b;
    book_init(&b);
    BookRecipe a = recipe(1, 10, 100, 200, 28, 300);
    BookRecipe other_format = recipe(1, 10, 100, 200, 87, 20);
    BookRecipe other_signature = recipe(1, 11, 100, 200, 28, 40);
    BookRecipe mesh = a;
    mesh.flags = RECIPE_MESH;
    CHECK(book_recipe_id(a) != book_recipe_id(other_format) &&
          book_recipe_id(a) != book_recipe_id(other_signature) && book_recipe_id(a) != book_recipe_id(mesh));
    // Not keyed by the time.
    BookRecipe slower = a;
    slower.driver_ms = 9000;
    CHECK(book_recipe_id(a) == book_recipe_id(slower));
    CHECK(book_merge_recipe(&b, a) == BOOK_CHANGE_NEW);
    CHECK(book_merge_recipe(&b, other_format) == BOOK_CHANGE_NEW);
    CHECK(book_merge_recipe(&b, a) == BOOK_CHANGE_NONE);
    CHECK(book_merge_recipe(&b, slower, true) == BOOK_CHANGE_TIME);
    CHECK(book_find_recipe(&b, 1, book_recipe_id(a))->driver_ms == 300); // a dry run changes nothing
    CHECK(book_merge_recipe(&b, slower) == BOOK_CHANGE_TIME);
    CHECK(book_find_recipe(&b, 1, book_recipe_id(a))->driver_ms == 9000);
    CHECK(!book_find_recipe(&b, 2, book_recipe_id(a)));
    // Another root signature replaces the one it was recorded with.
    CHECK(book_merge_recipe(&b, other_signature, true) == BOOK_CHANGE_NEW && b.recipes[0].signature == 10);
    CHECK(book_merge_recipe(&b, other_signature) == BOOK_CHANGE_NEW && b.recipes.count == 2);
    CHECK(!book_find_recipe(&b, 1, book_recipe_id(a)));
    CHECK(book_find_recipe(&b, 1, book_recipe_id(other_signature))->driver_ms == 9000);
    CHECK(book_has_stage(&b, 100, 11));
    // An identity's formats, distinct, in recording order, at most as many as asked for.
    PipelineOutputs outs[PIPELINE_BOOK_MAX_OUTPUTS];
    CHECK(book_recipe_outputs(&b, 1, outs, PIPELINE_BOOK_MAX_OUTPUTS) == 2);
    CHECK(outs[0].render_target_formats[0] == 28 && outs[1].render_target_formats[0] == 87);
    CHECK(book_recipe_outputs(&b, 1, outs, 1) == 1 && outs[0].render_target_formats[0] == 28);
    CHECK(book_recipe_outputs(&b, 2, outs, PIPELINE_BOOK_MAX_OUTPUTS) == 0);
    // Enough recipes to grow the index several times, all still found.
    for (u32 i = 0; i < 1500; i++)
        book_merge_recipe(&b, recipe(1000 + i * 977, 10, 1 + i, 0, (u8)i, i));
    bool all = true;
    for (u32 i = 0; i < 1500; i++) {
        BookRecipe q = recipe(1000 + i * 977, 10, 1 + i, 0, (u8)i, 0);
        const BookRecipe* f = book_find_recipe(&b, q.identity, book_recipe_id(q));
        all &= f && f->programs[0] == 1 + i && f->driver_ms == i &&
               memcmp(&f->fixed, &q.fixed, sizeof(q.fixed)) == 0;
    }
    CHECK(all);
    book_free(&b);

    // Records: whole recipes, an update merged, a torn tail ends the log.
    const u64 gen = 0x77;
    u8 blob[32] = {5, 4, 3};
    usize bytes = book_signature_record_bytes(sizeof(blob)) + 3 * BOOK_RECIPE_RECORD_BYTES;
    u8* data = (u8*)malloc(bytes);
    usize size = book_encode_signature(10, blob, sizeof(blob), gen, data);
    size += book_encode_recipe(a, gen, data + size);
    size += book_encode_recipe(other_format, gen, data + size);
    size += book_encode_recipe(slower, gen, data + size);
    CHECK(size == bytes);
    book_init(&b);
    CHECK(book_decode(&b, data, size, gen) == size);
    CHECK(b.recipes.count == 2 && b.recipes[0].driver_ms == 9000);
    CHECK(memcmp(&b.recipes[1], &other_format, sizeof(other_format)) == 0);
    book_free(&b);
    book_init(&b);
    CHECK(book_decode(&b, data, size - 5, gen) == size - BOOK_RECIPE_RECORD_BYTES);
    CHECK(b.recipes.count == 2 && b.recipes[0].driver_ms == 300);
    book_free(&b);
    free(data);

    // Warm order: recording order, without those made, without a vertex program or a stored signature.
    book_init(&b);
    book_add_signature(&b, 10, blob, sizeof(blob));
    book_merge_recipe(&b, recipe(5, 10, 105, 205, 28, 10));  // 0
    book_merge_recipe(&b, recipe(6, 10, 106, 0, 28, 9000));  // 1: no pixel program: fine
    book_merge_recipe(&b, recipe(7, 99, 107, 207, 28, 10));  // 2: its signature isn't stored
    book_merge_recipe(&b, recipe(8, 10, 0, 208, 28, 10));    // 3: no vertex program
    book_merge_recipe(&b, recipe(9, 10, 109, 209, 28, 10));  // 4: made already
    book_merge_recipe(&b, recipe(10, 10, 110, 210, 28, 10)); // 5
    WarmSet done = {};
    done.ids.push(book_recipe_id(recipe(9, 10, 109, 209, 28, 0)));
    warm_set_sort(&done);
    u32 order[8];
    u32 n = book_recipe_warm_order(&b, &done, order);
    u32 expected[] = {0, 1, 5};
    CHECK(n == ARRAY_COUNT(expected) && memcmp(order, expected, sizeof(expected)) == 0);
    done.ids.release();

    // A runtime replay retains live objects, not files: choose only the costliest
    // reconstructible draws that fit, even if they were recorded much earlier.
    PipelineBook replay;
    book_init(&replay);
    book_add_signature(&replay, 10, blob, sizeof(blob));
    book_merge_recipe(&replay, recipe(5, 10, 105, 205, 28, 3000));
    book_merge_recipe(&replay, recipe(6, 10, 106, 0, 28, 9000));
    book_merge_recipe(&replay, recipe(7, 99, 107, 207, 28, 15000)); // missing signature
    book_merge_recipe(&replay, recipe(8, 10, 0, 208, 28, 15000));   // missing program
    book_merge_recipe(&replay, recipe(9, 10, 109, 209, 28, 3000));
    BookRecipe rect = recipe(10, 10, 110, 210, 28, 12000);
    rect.outputs.rect_list = 1;
    book_merge_recipe(&replay, rect);
    book_merge_recipe(&replay, recipe(11, 10, 111, 211, 28, 10));
    book_merge(&replay, entry(12, 10, 112, BOOK_DISPATCHED, 5000));
    book_merge(&replay, entry(13, 10, 113, 0, 20000)); // never dispatched
    book_merge_recipe(&replay, recipe(14, 10, 114, 214, 28, 750));
    BookReplay plan[8];
    CHECK(book_replay_order(&replay, plan, 0) == 0);
    CHECK(book_replay_order(&replay, plan, 2) == 2 && !plan[0].compute && plan[0].index == 5 &&
          !plan[1].compute && plan[1].index == 1);
    CHECK(book_replay_order(&replay, plan, 8) == 6 && plan[2].compute && plan[2].index == 0 &&
          plan[3].index == 0 && plan[4].index == 4 && plan[5].driver_ms == 750);
    book_free(&replay);

    // Carried with compute entries: re-encoded whole for a new generation, `keep` checking both programs,
    // identities the newer book has recipes of winning.
    book_merge(&b, entry(1, 10, 11, 0, 50));
    usize all_bytes = book_encoded_bytes(&b);
    data = (u8*)malloc(all_bytes);
    CHECK(book_encode_all(&b, gen + 1, data) == all_bytes);
    PipelineBook c;
    book_init(&c);
    CHECK(book_decode(&c, data, all_bytes, gen + 1) == all_bytes);
    CHECK(c.recipes.count == b.recipes.count && c.pipelines.count == 1 &&
          memcmp(c.recipes.data, b.recipes.data, b.recipes.count * sizeof(BookRecipe)) == 0);
    book_free(&c);
    free(data);
    PipelineBook into;
    book_init(&into);
    book_add_signature(&into, 10, blob, sizeof(blob));
    book_merge_recipe(&into, recipe(10, 10, 110, 210, 87, 1)); // identity 10 known, with other formats
    u32 dropped = 0;
    u32 added = book_carry(&into, &b, keep_not_22, &dropped);
    // Recipes 5, 6, 9 and entry 1 come; 7 has no signature; 8 has no vertex program; 10 is known.
    CHECK(added == 4 && dropped == 1);
    CHECK(into.recipes.count == 4 && book_recipe_outputs(&into, 10, outs, 4) == 1 &&
          outs[0].render_target_formats[0] == 87);
    book_free(&into);
    // A quad mask variant takes the root signature of the pipeline drawn without; alone it keeps its own.
    book_init(&into);
    PipelineBook older;
    book_init(&older);
    book_add_signature(&older, 10, blob, sizeof(blob));
    book_add_signature(&older, 11, blob, sizeof(blob));
    BookRecipe quad = recipe(30, 11, 130, 231, 28, 1);
    quad.outputs.quad_mask = 1;
    BookRecipe alone = quad;
    alone.identity = 31;
    book_merge_recipe(&older, quad);
    book_merge_recipe(&older, recipe(30, 10, 130, 230, 28, 1));
    book_merge_recipe(&older, alone);
    CHECK(book_carry(&into, &older, nullptr, &dropped) == 3 && into.recipes.count == 3);
    CHECK(into.recipes[0].outputs.quad_mask == 1 && into.recipes[0].signature == 10);
    CHECK(into.recipes[1].signature == 10 && into.recipes[2].signature == 11);
    book_free(&older);
    book_free(&into);
    // `keep` refusing a pixel program drops the recipe.
    book_init(&into);
    BookRecipe refused = recipe(20, 10, 120, 22, 28, 1);
    book_merge_recipe(&b, refused);
    book_carry(&into, &b, keep_not_22, &dropped);
    CHECK(!book_find_recipe(&into, 20, book_recipe_id(refused)) && dropped == 2);
    book_free(&into);
    book_free(&b);
}

// Writes a book file of an older format (2: precompiled pipelines) for `generation`.
static void write_old_book(const wchar_t* path, u64 generation, const u8* blob, u32 blob_size, u64 sig) {
    u8 data[1024];
    u32 head[2] = {0x42504c53u, 2};
    memcpy(data, head, 8);
    memcpy(data + 8, &generation, 8);
    usize size = 16;
    size += book_encode_signature(sig, blob, blob_size, generation, data + size);
    size += book_encode_pipeline(entry(1, sig, 11, BOOK_DISPATCHED, 2500), generation, data + size);
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    DWORD n = 0;
    CHECK(f != INVALID_HANDLE_VALUE && WriteFile(f, data, (DWORD)size, &n, nullptr) && n == size);
    CloseHandle(f);
}

static u32 book_file_format(const wchar_t* path) {
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                           nullptr);
    u32 head[2] = {};
    DWORD n = 0;
    if (f != INVALID_HANDLE_VALUE) {
        ReadFile(f, head, sizeof(head), &n, nullptr);
        CloseHandle(f);
    }
    return head[1];
}

// Recipe files: notes survive a reopen and carry over to another generation; a book of an older format is
// neither read (its own generation's: started again in the current one) nor carried over.
static void test_recipe_files() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], folder[MAX_PATH], path[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_recipe_test_%lu\\", temp, GetCurrentProcessId());
    const u64 gen = 0x00000000000000AAull, gen2 = 0x00000000000000BBull;
    u64 gens[] = {gen, gen2};
    for (u32 i = 0; i < 2; i++) {
        generation_folder(folder, root, gens[i]);
        remove_folder(folder);
    }
    RemoveDirectoryW(root);
    CHECK(CreateDirectoryW(root, nullptr));
    for (u32 i = 0; i < 2; i++) {
        generation_folder(folder, root, gens[i]);
        CHECK(CreateDirectoryW(folder, nullptr));
    }
    u8 blob[40] = {7, 7, 7};
    u64 sig = book_hash(blob, sizeof(blob));
    generation_folder(folder, root, gen);
    book_file(path, root, gen);
    write_old_book(path, gen, blob, sizeof(blob), sig);

    pipeline_book_open(root, folder, gen, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 0); // the older book's entry isn't read
    CHECK(book_file_format(path) == 3);
    BookPipeline e = entry(1, sig, 11, BOOK_DISPATCHED, 2500);
    pipeline_book_note(e, blob, sizeof(blob));
    BookRecipe r = recipe(5, sig, 105, 205, 28, 700);
    CHECK(pipeline_book_recipe_would_change(r));
    pipeline_book_note_recipe(r, nullptr, 0);
    CHECK(!pipeline_book_recipe_would_change(r));
    BookRecipe r2 = recipe(5, sig, 105, 205, 87, 30);
    pipeline_book_note_recipe(r2, nullptr, 0);
    pipeline_book_close();
    pipeline_book_open(root, folder, gen, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500); // the compute entry kept through the reopen
    PipelineOutputs outs[4];
    CHECK(pipeline_book_recipe_outputs(5, outs, 4) == 2 && outs[0].render_target_formats[0] == 28 &&
          outs[1].render_target_formats[0] == 87);
    const PipelineBook* b = pipeline_book_hold();
    const BookRecipe* found = book_find_recipe(b, 5, book_recipe_id(r));
    CHECK(found && memcmp(found, &r, sizeof(r)) == 0);
    pipeline_book_release();
    pipeline_book_close();
    CHECK(pipeline_book_recipe_outputs(5, outs, 4) == 0); // no book open

    // Another generation starts from it, recipes included; an older-format book is no source.
    generation_folder(folder, root, gen2);
    pipeline_book_open(root, folder, gen2, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 2500 && pipeline_book_recipe_outputs(5, outs, 4) == 2);
    pipeline_book_close();
    book_file(path, root, gen2);
    DeleteFileW(path);
    book_file(path, root, gen);
    write_old_book(path, gen, blob, sizeof(blob), sig);
    pipeline_book_open(root, folder, gen2, nullptr);
    CHECK(pipeline_book_driver_ms(1) == 0);
    pipeline_book_close();

    for (u32 i = 0; i < 2; i++) {
        generation_folder(folder, root, gens[i]);
        remove_folder(folder);
    }
    RemoveDirectoryW(root);
}

static bool touch_file(const wchar_t* path) {
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    CloseHandle(f);
    return true;
}

static bool file_exists(const wchar_t* path) {
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

// A refusal (the driver returned an error at warm-up, which the title's own process may well meet): it
// keeps the entry out of the warm-up for this driver/generation, but never out of the title's. The log
// hands it back in `done` after a reopen while warm_log_is_bad stays false: in memory right after the
// append, after the reopen and after a read-only load. Failures stay bad (a later failure of the same
// entry wins); another driver starts over.
static void test_warm_log_refused() {
    wchar_t temp[MAX_PATH], folder[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(folder, MAX_PATH, L"%ssludgemu_warm_refused_%lu\\", temp, GetCurrentProcessId());
    remove_folder(folder);
    CHECK(CreateDirectoryW(folder, nullptr));

    const u64 fp = 0x0F1E2D3C4B5A6978ull;
    const u64 refused_id = 0xDEADBEEFCAFE0010ull;
    const u64 failed_id = 0xDEADBEEFCAFE0014ull; // BAD records arrive out of sort order
    const u64 both_id = 0xDEADBEEFCAFE0012ull;
    const u64 other_id = 0xDEADBEEFCAFE0013ull;
    const u64 flat_program = 0xDEADBEEFCAFE0015ull;
    WarmSet done = {};
    CHECK(warm_log_open(folder, fp, &done));
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(warm_log_append(refused_id, WARM_OUTCOME_REFUSED));
    CHECK(!warm_log_is_bad(refused_id)); // a refusal is not a failure: the title still makes it
    CHECK(warm_log_append(failed_id, WARM_OUTCOME_BAD));
    CHECK(warm_log_is_bad(failed_id));
    CHECK(!warm_log_is_bad(refused_id));
    // A refusal of an entry that fails later is a failure: the bad query follows the later record.
    CHECK(warm_log_append(both_id, WARM_OUTCOME_REFUSED));
    CHECK(!warm_log_is_bad(both_id));
    CHECK(warm_log_append(both_id, WARM_OUTCOME_BAD));
    CHECK(warm_log_is_bad(both_id));
    // A program built flat is neither a failure nor kept out of the warm-up.
    CHECK(!warm_log_is_flat(flat_program));
    CHECK(warm_log_append(flat_program, WARM_OUTCOME_FLAT));
    CHECK(warm_log_is_flat(flat_program) && !warm_log_is_bad(flat_program));
    CHECK(!warm_log_is_flat(failed_id));
    warm_log_close();
    CHECK(!warm_log_is_flat(flat_program));
    done.ids.release();

    // Reopened: the refusals are kept out of this run's warm-up, the failure (its first) only out of the
    // title's process.
    CHECK(warm_log_open(folder, fp, &done));
    CHECK(warm_set_has(&done, refused_id));
    CHECK(!warm_set_has(&done, failed_id));
    CHECK(warm_set_has(&done, both_id));
    CHECK(!warm_set_has(&done, other_id));
    CHECK(!warm_set_has(&done, flat_program));
    CHECK(warm_log_is_flat(flat_program));
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(warm_log_is_bad(failed_id));
    CHECK(warm_log_is_bad(both_id));
    warm_log_close();
    done.ids.release();

    // A read-only load (--no-warm-pipelines) reports the failures, never the refusal.
    warm_log_load_bad(folder, fp);
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(warm_log_is_bad(failed_id));
    CHECK(warm_log_is_bad(both_id));
    CHECK(!warm_log_is_bad(other_id));
    CHECK(warm_log_is_flat(flat_program));
    warm_log_close();

    // A refusal appended in the open session stays out of the bad query as well.
    CHECK(warm_log_open(folder, fp, &done));
    CHECK(warm_log_append(refused_id, WARM_OUTCOME_REFUSED));
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(warm_log_is_bad(failed_id));
    warm_log_close();
    done.ids.release();

    // Another driver: everything is tried again, nothing is bad.
    CHECK(warm_log_open(folder, fp ^ 1ull, &done));
    CHECK(done.ids.count == 0);
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(!warm_log_is_bad(failed_id));
    CHECK(!warm_log_is_bad(both_id));
    CHECK(!warm_log_is_flat(flat_program));
    warm_log_close();
    done.ids.release();
    warm_log_load_bad(folder, fp ^ 1ull);
    CHECK(!warm_log_is_bad(refused_id));
    CHECK(!warm_log_is_bad(failed_id));
    warm_log_close();

    remove_folder(folder);
}

static void test_warm_log_bad_query() {
    wchar_t temp[MAX_PATH], folder[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(folder, MAX_PATH, L"%ssludgemu_warm_bad_%lu\\", temp, GetCurrentProcessId());
    remove_folder(folder);
    CHECK(CreateDirectoryW(folder, nullptr));

    const u64 fp = 0x1122334455667788ull;
    const u64 bad_id = 0xDEADBEEFCAFE0001ull;
    const u64 good_id = 0xDEADBEEFCAFE0002ull;
    WarmSet done = {};
    CHECK(warm_log_open(folder, fp, &done));
    CHECK(!warm_log_is_bad(bad_id));
    CHECK(warm_log_append(bad_id, WARM_OUTCOME_BAD));
    CHECK(warm_log_is_bad(bad_id));
    CHECK(!warm_log_is_bad(good_id));
    warm_log_close();
    done.ids.release();

    // Read-only load (as in --no-warm-pipelines runs) still reports bad entries.
    CHECK(!warm_log_is_bad(bad_id));
    warm_log_load_bad(folder, fp);
    CHECK(warm_log_is_bad(bad_id));
    CHECK(!warm_log_is_bad(good_id));
    warm_log_close();

    // Another driver fingerprint ignores earlier failures.
    warm_log_load_bad(folder, fp ^ 1ull);
    CHECK(!warm_log_is_bad(bad_id));
    warm_log_close();

    // warm_log_mark after read-only load preserves prior entries and persists the new one.
    const u64 live_bad_id = 0xDEADBEEFCAFE0003ull;
    const u64 live_flat_id = 0xDEADBEEFCAFE0005ull;
    warm_log_load_bad(folder, fp);
    CHECK(warm_log_is_bad(bad_id));
    CHECK(!warm_log_is_bad(live_bad_id));
    CHECK(warm_log_mark(folder, fp, live_bad_id, WARM_OUTCOME_BAD));
    CHECK(warm_log_mark(folder, fp, live_flat_id, WARM_OUTCOME_FLAT));
    CHECK(warm_log_is_bad(bad_id));
    CHECK(warm_log_is_bad(live_bad_id));
    CHECK(warm_log_is_flat(live_flat_id) && !warm_log_is_bad(live_flat_id));
    warm_log_close();

    warm_log_load_bad(folder, fp);
    CHECK(warm_log_is_bad(bad_id));
    CHECK(warm_log_is_bad(live_bad_id));
    CHECK(warm_log_is_flat(live_flat_id) && !warm_log_is_bad(live_flat_id));
    CHECK(!warm_log_is_bad(good_id));
    warm_log_close();

    // warm_log_mark on an empty folder (cold boot, no prior warmed.log) creates and persists it.
    remove_folder(folder);
    CHECK(CreateDirectoryW(folder, nullptr));
    const u64 cold_bad_id = 0xDEADBEEFCAFE0004ull;
    CHECK(!warm_log_is_bad(cold_bad_id));
    CHECK(warm_log_mark(folder, fp, cold_bad_id, WARM_OUTCOME_BAD));
    CHECK(warm_log_is_bad(cold_bad_id));
    warm_log_close();

    warm_log_load_bad(folder, fp);
    CHECK(warm_log_is_bad(cold_bad_id));
    warm_log_close();

    // A list an ended run left behind: untouched while a warmer owns the log, removed by a no-warm
    // load that can hold the log exclusively (the ended run is then the only possible author).
    wchar_t stale[MAX_PATH];
    _snwprintf(stale, MAX_PATH, L"%swarm.111.list", folder);
    stale[MAX_PATH - 1] = 0;
    CHECK(touch_file(stale));
    WarmSet held = {};
    CHECK(warm_log_open(folder, fp, &held));
    warm_log_load_bad(folder, fp); // no-op while this process owns the log: nothing removed
    CHECK(file_exists(stale));
    warm_log_close();
    held.ids.release();
    warm_log_load_bad(folder, fp);
    CHECK(!file_exists(stale));
    CHECK(warm_log_is_bad(cold_bad_id)); // the load itself still works
    warm_log_close();

    remove_folder(folder);
}

void test_pipeline_book() {
    test_merge();
    test_records();
    test_warm_order();
    test_warm_log();
    test_encode_all();
    test_book_carry();
    test_files();
    test_carry_over();
    test_recipes();
    test_undrawn_recipes();
    test_recipe_files();
    test_warm_log_refused();
    test_warm_log_bad_query();
}
