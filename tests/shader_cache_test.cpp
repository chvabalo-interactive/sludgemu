// The shader cache: programs and records round trip, and anything that doesn't match exactly (another
// generation, another program, damage, truncation) misses instead of loading.

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "gpu/shader_cache.h"
#include "gpu/warm_programs.h"
#include "test.h"

static void make_binary(ShaderBinary* b, u32 seed) {
    memset(b, 0, sizeof(*b));
    b->dxil_size = 1000 + seed;
    b->dxil = shader_binary_alloc(b->dxil_size);
    b->dxil_owner = b->dxil;
    for (usize i = 0; i < b->dxil_size; i++)
        ((u8*)b->dxil)[i] = (u8)(i * 7 + seed);
    b->vertex_element_mask = 0x5 + seed;
    b->element_format[3] = 41;
    b->ps_target_mask = 0x3;
    b->ps_writes_depth = true;
    b->writes_memory = (seed & 1) == 0;
    b->sampler_count = 2;
    b->samplers[1].filter = 0x55;
    b->samplers[1].max_lod = 13.5f;
    b->table_reach[7] = 300;
    b->table_reach[8] = 0xFFFF;
    b->vs_param_mask = 0x1F;
    b->empty_acceleration_structure = true;
}

static bool same(const ShaderBinary& a, const ShaderBinary& b) {
    return a.dxil_size == b.dxil_size && memcmp(a.dxil, b.dxil, a.dxil_size) == 0 &&
           a.vertex_element_mask == b.vertex_element_mask &&
           memcmp(a.element_format, b.element_format, sizeof(a.element_format)) == 0 &&
           a.ps_target_mask == b.ps_target_mask && a.ps_writes_depth == b.ps_writes_depth &&
           a.writes_memory == b.writes_memory &&
           a.sampler_count == b.sampler_count && memcmp(a.samplers, b.samplers, sizeof(a.samplers)) == 0 &&
           memcmp(a.table_reach, b.table_reach, sizeof(a.table_reach)) == 0 &&
           a.vs_param_mask == b.vs_param_mask &&
           a.empty_acceleration_structure == b.empty_acceleration_structure;
}

static bool load_matches(u64 key, u32 code_size, const ShaderBinary& expected) {
    ShaderBinary got;
    if (!shader_cache_load(key, code_size, &got))
        return false;
    bool ok = same(got, expected);
    shader_binary_free(&got);
    return ok;
}

// Damages the pack file: `cut` bytes off its end, or else the byte at `flip` flipped (counted
// from the end when negative). Must be called while the cache is closed (Windows locks mapped views).
static bool damage_cache_file(const wchar_t* folder, const wchar_t* file, u32 cut, s64 flip) {
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", folder, file);
    HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size;
    bool ok = GetFileSizeEx(f, &size) != 0;
    if (cut) {
        LARGE_INTEGER end;
        end.QuadPart = size.QuadPart - cut;
        ok = ok && SetFilePointerEx(f, end, nullptr, FILE_BEGIN) && SetEndOfFile(f);
    } else {
        LARGE_INTEGER at;
        at.QuadPart = flip < 0 ? size.QuadPart + flip : flip;
        u8 byte = 0;
        DWORD n = 0;
        ok = ok && SetFilePointerEx(f, at, nullptr, FILE_BEGIN) && ReadFile(f, &byte, 1, &n, nullptr) &&
             n == 1;
        byte ^= 0x10;
        ok = ok && SetFilePointerEx(f, at, nullptr, FILE_BEGIN) && WriteFile(f, &byte, 1, &n, nullptr) &&
             n == 1;
    }
    CloseHandle(f);
    return ok;
}

static bool damage_pack(const wchar_t* folder, u32 cut, s64 flip) {
    return damage_cache_file(folder, L"programs.pack", cut, flip);
}

static bool warm_matches(const ShaderWarmMetadata& m, const ShaderBinary& b, bool graphics) {
    return m.dxil_size == b.dxil_size &&
           m.digest == (graphics ? pipeline_digest_bytes(b.dxil, b.dxil_size, 1)
                                 : pipeline_digest_hash(b.dxil, b.dxil_size)) &&
           m.vs_param_mask == b.vs_param_mask && m.vertex_element_mask == b.vertex_element_mask &&
           !memcmp(m.element_format, b.element_format, sizeof(m.element_format));
}

static void append_garbage_to_records(u32 bytes) {
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%spipelines.log", shader_cache_folder());
    HANDLE f = CreateFileW(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           0, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    u8 junk[64];
    memset(junk, 0xAB, sizeof(junk));
    DWORD n = 0;
    WriteFile(f, junk, bytes, &n, nullptr);
    CloseHandle(f);
}

static void remove_tree(const wchar_t* dir) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s\\*", dir);
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L".."))
                continue;
            _snwprintf(path, MAX_PATH, L"%s\\%s", dir, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                remove_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(find, &fd));
        FindClose(find);
    }
    RemoveDirectoryW(dir);
}

// Dates a folder's last write `seconds` back (pruning goes by it).
static void set_written_ago(const wchar_t* folder, u64 seconds) {
    HANDLE h =
        CreateFileW(folder, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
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

void test_shader_cache() {
    wchar_t temp[MAX_PATH], root[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_cache_test_%lu", temp, GetCurrentProcessId());
    remove_tree(root);

    ShaderBinary a, b;
    make_binary(&a, 1);
    make_binary(&b, 2);
    const u64 gen1 = 0x1111222233334444ull, gen2 = 0x5555666677778888ull;

    // Round trip, by key and code size.
    CHECK(shader_cache_open(root, gen1));
    CHECK(!load_matches(0xA, 64, a)); // nothing yet
    CHECK(shader_cache_store(0xA, 64, a));
    CHECK(shader_cache_store(0xB, 96, b));
    CHECK(load_matches(0xA, 64, a));
    CHECK(load_matches(0xB, 96, b));
    CHECK(!load_matches(0xC, 64, a));
    CHECK(!load_matches(0xA, 65, a));      // same key, other code: a collision, not a hit
    CHECK(shader_cache_store(0xA, 64, b)); // replaced whole
    CHECK(load_matches(0xA, 64, b));
    CHECK(shader_cache_store(0xA, 64, a));

    // Shared stages, colliding buckets and a stale code size must not exchange metadata.
    WarmPrograms batch = {};
    CHECK(!batch.init(0x80000000u, true)); // two stage indices per recipe would overflow
    CHECK(batch.init(2, true));
    batch.add(0xA, 64);
    batch.add(0xB, 96);
    batch.add(0xA, 65);
    batch.add(0xA, 64);
    CHECK(batch.count == 3);
    CHECK(batch.allocate_layouts());
    CHECK(batch.read(0) && batch.read(1) && !batch.read(2));
    CHECK(!batch.find(0xA, 65)->dxil_size);
    CHECK(batch.layout(*batch.find(0xA, 64)).vs_param_mask == a.vs_param_mask);
    BookRecipe recipe = {};
    recipe.programs[0] = 0xA;
    recipe.code_sizes[0] = 64;
    recipe.fixed.element_count = 4;
    recipe.fixed.elements[2].offset = 16;
    recipe.outputs.sample_count = 1;
    D3D12_SHADER_BYTECODE gs = {b.dxil, b.dxil_size};
    for (u32 kind = 0; kind < 3; kind++) {
        recipe.flags = kind == 2 ? RECIPE_MESH : 0;
        recipe.outputs.rect_list = kind == 1;
        recipe.programs[1] = kind ? 0xB : 0;
        recipe.code_sizes[1] = kind ? 96 : 0;
        const auto* geometry = kind == 1 ? &gs : nullptr;
        GraphicsPipelineDesc desc;
        CHECK(graphics_pipeline_describe(recipe.fixed, recipe.outputs, kind == 2, nullptr, a,
                                         kind ? &b : nullptr, geometry, &desc));
        PipelineDigest expected, actual;
        graphics_pipeline_digest(desc, &expected);
        expected.parts[PIPELINE_DIGEST_SIGNATURE] = 123;
        u64 bytes = 0;
        CHECK(batch.recipe_digest(recipe, geometry, 123, &actual, &bytes));
        CHECK(bytes == a.dxil_size + (kind ? b.dxil_size : 0));
        CHECK(!memcmp(expected.parts, actual.parts, sizeof(actual.parts)));
    }
    batch.release();

    // Warm metadata persists only for an exact, stable pack. Close/reopen first so the writer's
    // file timestamps have settled, then prove both distinct digest seeds, full graphics metadata,
    // a wrong code size, mutation invalidation, and a damaged optional index. An unsupported
    // filesystem simply cannot certify hints; ordinary validated reads still work.
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    shader_cache_warm_begin();
    const bool warm_supported = shader_cache_warm_current();
    ShaderWarmMetadata meta = {};
    bool hinted = true;
    CHECK(shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, a, true));
    CHECK(shader_cache_warm_load(0xA, 64, false, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, a, false));
    CHECK(shader_cache_warm_load(0xB, 96, true, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, b, true));
    CHECK(!shader_cache_warm_load(0xA, 65, true, &meta, true, &hinted));
    shader_cache_warm_end();
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    shader_cache_warm_begin();
    CHECK(shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted));
    CHECK(hinted == warm_supported && warm_matches(meta, a, true));
    CHECK(shader_cache_warm_load(0xA, 64, false, &meta, true, &hinted));
    CHECK(hinted == warm_supported && warm_matches(meta, a, false));
    CHECK(!shader_cache_warm_load(0xA, 65, true, &meta, true, &hinted));
    CHECK(shader_cache_store(0xA, 64, b)); // appended replacement, same key, different pack offset
    CHECK(!shader_cache_warm_current()); // even another key's old hint must not be used now
    CHECK(shader_cache_warm_load(0xA, 64, true, &meta, false, &hinted));
    CHECK(!hinted && warm_matches(meta, b, true));
    CHECK(shader_cache_warm_load(0xB, 96, true, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, b, true));
    shader_cache_warm_end();
    CHECK(shader_cache_store(0xA, 64, a)); // restore test state
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    shader_cache_warm_begin();
    CHECK(shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, a, true));
    shader_cache_warm_end();
    wchar_t warm_folder[MAX_PATH];
    wcscpy(warm_folder, shader_cache_folder());
    shader_cache_close();
    if (warm_supported) {
        CHECK(damage_cache_file(warm_folder, L"warm-programs.idx", 0, 0));
        CHECK(shader_cache_open(root, gen1));
        shader_cache_warm_begin();
        CHECK(shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted));
        CHECK(!hinted && warm_matches(meta, a, true)); // corrupt index falls back
        shader_cache_warm_end();
        shader_cache_close();
        // Replacement by a byte-identical copy has a different file identity. No stale hint.
        wchar_t old_pack[MAX_PATH], copy_pack[MAX_PATH];
        _snwprintf(old_pack, MAX_PATH, L"%sprograms.pack", warm_folder);
        _snwprintf(copy_pack, MAX_PATH, L"%sprograms.replacement", warm_folder);
        CHECK(CopyFileW(old_pack, copy_pack, FALSE));
        CHECK(MoveFileExW(copy_pack, old_pack, MOVEFILE_REPLACE_EXISTING));
    }
    CHECK(shader_cache_open(root, gen1));
    shader_cache_warm_begin();
    CHECK(shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted));
    CHECK(!hinted && warm_matches(meta, a, true));
    shader_cache_warm_end();

    // Damage in programs.pack: flipped DXIL byte, truncated tail record, and append recovery.
    wchar_t gen1_folder[MAX_PATH];
    wcscpy(gen1_folder, shader_cache_folder());
    shader_cache_close();
    // Flip the last DXIL byte of the last appended record (0xA).
    CHECK(damage_pack(gen1_folder, 0, -1));
    CHECK(shader_cache_open(root, gen1));
    shader_cache_warm_begin();
    CHECK(!shader_cache_warm_load(0xA, 64, true, &meta, true, &hinted)); // same-size pack corruption
    CHECK(!hinted);
    shader_cache_warm_end();
    CHECK(!load_matches(0xA, 64, a));
    CHECK(load_matches(0xB, 96, b)); // earlier record still valid
    CHECK(batch.init(2, false));
    batch.add(0xA, 64);
    batch.add(0xB, 96);
    CHECK(!batch.read(0));
    CHECK(batch.read(1) && batch.find(0xB, 96)->digest == pipeline_digest_hash(b.dxil, b.dxil_size));
    {
        // Loads read the record at its offset and own a copy of its DXIL (no whole-pack mapping).
        ShaderBinary got;
        CHECK(shader_cache_load(0xB, 96, &got));
        shader_binary_free(&got);
    }
    // A damaged record still has an index entry. Block both repair paths; the warm-up
    // must not return a digest or expose the bad payload as a usable shader.
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1, false));
    wchar_t blocked[MAX_PATH];
    _snwprintf(blocked, MAX_PATH, L"%s000000000000000a.prog", gen1_folder);
    CHECK(CreateDirectoryW(blocked, nullptr));
    CHECK(!shader_cache_store(0xA, 64, a));
    CHECK(!batch.read(0) && !batch.find(0xA, 64)->dxil_size);
    CHECK(RemoveDirectoryW(blocked));
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    // Storing again appends and restores 0xA immediately.
    CHECK(shader_cache_store(0xA, 64, a));
    CHECK(batch.read(0) && batch.find(0xA, 64)->digest == pipeline_digest_hash(a.dxil, a.dxil_size));
    batch.release();
    CHECK(load_matches(0xA, 64, a));
    shader_cache_close();
    // Truncated tail record is cut cleanly on reopen, leaving earlier records intact.
    CHECK(damage_pack(gen1_folder, 5, 0));
    CHECK(shader_cache_open(root, gen1));
    CHECK(load_matches(0xB, 96, b));
    CHECK(shader_cache_store(0xA, 64, a));
    CHECK(load_matches(0xA, 64, a));
    // Reopen read-only (as warm_pool helpers do) and verify loads work + legacy .prog fallback.
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1, false));
    CHECK(load_matches(0xA, 64, a));
    CHECK(load_matches(0xB, 96, b));
    CHECK(shader_cache_store(0xC, 48, b)); // read-only pack writes legacy 0xC.prog
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    CHECK(load_matches(0xC, 48, b)); // migrates legacy 0xC.prog into programs.pack
    ShaderBinary got;

    // Records: round trip, and a damaged tail ends the log there.
    CacheRecord records[8];
    CHECK(shader_cache_read_records(records, 8) == 0);
    CacheRecord r1 = {0x1234, {1, 2, 3}}, r2 = {0x5678, {4, 5, 6, 7}};
    CHECK(shader_cache_append_record(r1));
    CHECK(shader_cache_append_record(r2));

    // Negative cache: persists across reopen in same generation, misses in another generation.
    CHECK(!shader_cache_is_failed(0xDEAD, 128));
    shader_cache_mark_failed(0xDEAD, 128);
    CHECK(shader_cache_is_failed(0xDEAD, 128));
    CHECK(!shader_cache_is_failed(0xDEAD, 129));
    shader_cache_close();

    // Another generation sees none of it: not the programs, not the records, not the failed entries.
    CHECK(shader_cache_open(root, gen2));
    CHECK(!load_matches(0xA, 64, a));
    CHECK(!shader_cache_is_failed(0xDEAD, 128));
    CHECK(shader_cache_read_records(records, 8) == 0);
    shader_cache_close();

    CHECK(shader_cache_open(root, gen1));
    CHECK(load_matches(0xA, 64, a));
    CHECK(shader_cache_is_failed(0xDEAD, 128));
    CHECK(shader_cache_read_records(records, 8) == 2);
    CHECK(records[0].id == r1.id && memcmp(records[0].data, r1.data, sizeof(r1.data)) == 0);
    CHECK(records[1].id == r2.id && memcmp(records[1].data, r2.data, sizeof(r2.data)) == 0);
    CHECK(shader_cache_read_records(records, 1) == 1); // capacity: the rest is dropped
    shader_cache_close();
    CHECK(shader_cache_open(root, gen1));
    CHECK(shader_cache_read_records(records, 8) == 1);
    shader_cache_close();
    append_garbage_to_records(20); // an interrupted append
    CHECK(shader_cache_open(root, gen1));
    CHECK(shader_cache_read_records(records, 8) == 1);
    CHECK(shader_cache_append_record(r2)); // continues after the last good record
    shader_cache_close();
    append_garbage_to_records(32); // a whole record's worth of damage
    CHECK(shader_cache_open(root, gen1));
    CHECK(shader_cache_read_records(records, 8) == 2);
    CHECK(records[1].id == r2.id);

    // Pruning keeps the open generation and recent ones, removes old ones.
    wchar_t old_folder[MAX_PATH];
    _snwprintf(old_folder, MAX_PATH, L"%s\\%016llx", root, (unsigned long long)gen2);
    CHECK(shader_cache_prune(14, 4) == 0);
    set_written_ago(old_folder, 30ull * 24 * 3600);
    CHECK(shader_cache_prune(14, 4) == 1);
    CHECK(GetFileAttributesW(old_folder) == INVALID_FILE_ATTRIBUTES);
    CHECK(load_matches(0xA, 64, a));

    // Past the most recently used few, generations go whatever their age: of six recent ones (made
    // a minute apart, the first one longest ago), the two used longest ago go.
    wchar_t recent[6][MAX_PATH];
    for (u32 i = 0; i < 6; i++) {
        _snwprintf(recent[i], MAX_PATH, L"%s\\%016llx", root, 0xAB00000000000000ull + i);
        CHECK(CreateDirectoryW(recent[i], nullptr));
        set_written_ago(recent[i], (6 - i) * 60ull);
    }
    CHECK(shader_cache_prune(14, 4) == 2);
    for (u32 i = 0; i < 6; i++)
        CHECK((GetFileAttributesW(recent[i]) == INVALID_FILE_ATTRIBUTES) == (i < 2));
    CHECK(shader_cache_prune(14, 0) == 4); // keeping none: all but the open one
    CHECK(load_matches(0xA, 64, a));
    shader_cache_close();

    // Closed: everything misses.
    CHECK(!shader_cache_load(0xA, 64, &got));
    CHECK(!shader_cache_store(0xA, 64, a));
    shader_binary_free(&a);
    shader_binary_free(&b);
    remove_tree(root);
}

// Loaded DXIL ownership: a loaded binary owns its record allocation, so its bytes survive cache
// close (no mapping is kept), and concurrent loads of distinct records each verify and free
// cleanly through the overlapped read path.
struct OwnWork {
    u32 tid;
    volatile long ok;
};

static u8 own_byte(u32 record, usize j) {
    return (u8)(record * 13 + j * 3 + 1);
}

static DWORD WINAPI own_worker(void* param) {
    OwnWork* w = (OwnWork*)param;
    long ok = 0;
    u8 expected[4096];
    for (u32 i = w->tid; i < 64; i += 8) {
        usize size = 512 + i * 37;
        for (usize j = 0; j < size; j++)
            expected[j] = own_byte(i, j);
        ShaderBinary got;
        if (shader_cache_load(0xD000ull + i, 64 + (i % 32), &got)) {
            ok += got.dxil_size == size && got.dxil && memcmp(got.dxil, expected, size) == 0;
            shader_binary_free(&got);
        }
    }
    w->ok = ok;
    return 0;
}

void test_shader_cache_ownership() {
    wchar_t temp[MAX_PATH], root[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_own_test_%lu", temp, GetCurrentProcessId());
    remove_tree(root);
    const u64 gen = 0x0BAD5EED0BAD5EEDull;
    CHECK(shader_cache_open(root, gen));
    for (u32 i = 0; i < 64; i++) {
        ShaderBinary b;
        memset(&b, 0, sizeof(b));
        b.dxil_size = 512 + i * 37;
        b.dxil = shader_binary_alloc(b.dxil_size);
        CHECK(b.dxil != nullptr);
        if (!b.dxil)
            break;
        b.dxil_owner = b.dxil;
        for (usize j = 0; j < b.dxil_size; j++)
            ((u8*)b.dxil)[j] = own_byte(i, j);
        CHECK(shader_cache_store(0xD000ull + i, 64 + (i % 32), b));
        shader_binary_free(&b);
    }
    shader_cache_close();
    CHECK(shader_cache_open(root, gen));
    {
        ShaderBinary got = {};
        bool loaded = shader_cache_load(0xD007ull, 64 + 7, &got);
        CHECK(loaded);
        shader_cache_close(); // ownership must survive the cache (and any read handle) closing
        if (loaded) {
            bool same_bytes = got.dxil_size == 512 + 7 * 37 && got.dxil != nullptr;
            for (usize j = 0; same_bytes && j < got.dxil_size; j++)
                same_bytes = ((const u8*)got.dxil)[j] == own_byte(7, j);
            CHECK(same_bytes);
            shader_binary_free(&got);
        }
    }
    CHECK(shader_cache_open(root, gen, false)); // read-only, as warm-pool helpers open it
    {
        OwnWork works[8] = {};
        HANDLE handles[8] = {};
        for (u32 t = 0; t < 8; t++) {
            works[t].tid = t;
            handles[t] = CreateThread(nullptr, 0, own_worker, &works[t], 0, nullptr);
            CHECK(handles[t] != nullptr);
        }
        long ok = 0;
        for (u32 t = 0; t < 8; t++) {
            WaitForSingleObject(handles[t], INFINITE);
            CloseHandle(handles[t]);
            ok += works[t].ok;
        }
        CHECK(ok == 64);
    }
    shader_cache_close();
    remove_tree(root);

    // Verify writes_memory round-trip (both true and false) and legacy record compatibility
    // (bit 1 cleared in the packed writes_depth u32 defaults conservatively to writes_memory = true).
    {
        wchar_t compat_root[MAX_PATH];
        _snwprintf(compat_root, MAX_PATH, L"%s_wm", root);
        remove_tree(compat_root);
        CHECK(shader_cache_open(compat_root, 0x777ull));
        ShaderBinary wm_false = {}, wm_true = {};
        make_binary(&wm_false, 1); // seed 1 -> writes_memory = false
        make_binary(&wm_true, 2);  // seed 2 -> writes_memory = true
        CHECK(!wm_false.writes_memory && wm_true.writes_memory);
        CHECK(shader_cache_store(0xE001ull, 128, wm_false));
        CHECK(shader_cache_store(0xE002ull, 128, wm_true));
        CHECK(load_matches(0xE001ull, 128, wm_false));
        CHECK(load_matches(0xE002ull, 128, wm_true));
        wchar_t pack_path[MAX_PATH];
        _snwprintf(pack_path, MAX_PATH, L"%sprograms.pack", shader_cache_folder());
        shader_cache_close();
        // Rewrite the first record's writes_depth word from (1|2|0)=3 to legacy 1 (ps_writes_depth=true,
        // writes_memory unknown -> must default to true) and recompute FNV-1a payload checksum.
        HANDLE f = CreateFileW(pack_path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        CHECK(f != INVALID_HANDLE_VALUE);
        if (f != INVALID_HANDLE_VALUE) {
            u8 hdr[40]; // magic(4)+format(4)+generation(8)+key(8)+code_size(4)+payload_size(4)+checksum(8)
            DWORD got_n = 0;
            CHECK(ReadFile(f, hdr, sizeof(hdr), &got_n, nullptr) && got_n == sizeof(hdr));
            u32 payload_size = 0;
            memcpy(&payload_size, hdr + 28, 4);
            u8* payload = (u8*)malloc(payload_size);
            CHECK(payload != nullptr);
            if (payload) {
                CHECK(ReadFile(f, payload, payload_size, &got_n, nullptr) && got_n == payload_size);
                // Payload layout: dxil_size(0), vertex_element_mask(4), ps_target_mask(8), writes_depth(12).
                u32 flags = 0;
                memcpy(&flags, payload + 12, 4);
                CHECK(flags == 3u); // ps_writes_depth=1, known=2, writes_memory=0
                flags = 1u;         // legacy: ps_writes_depth=1, known=0
                memcpy(payload + 12, &flags, 4);
                u64 h = 0xcbf29ce484222325ull;
                for (u32 i = 0; i < payload_size; i++) {
                    h ^= payload[i];
                    h *= 0x100000001b3ull;
                }
                memcpy(hdr + 32, &h, 8);
                LARGE_INTEGER zero = {};
                CHECK(SetFilePointerEx(f, zero, nullptr, FILE_BEGIN));
                CHECK(WriteFile(f, hdr, sizeof(hdr), &got_n, nullptr) && got_n == sizeof(hdr));
                CHECK(WriteFile(f, payload, payload_size, &got_n, nullptr) && got_n == payload_size);
                free(payload);
            }
            CloseHandle(f);
        }
        CHECK(shader_cache_open(compat_root, 0x777ull));
        ShaderBinary legacy_got = {};
        CHECK(shader_cache_load(0xE001ull, 128, &legacy_got));
        CHECK(legacy_got.ps_writes_depth);
        CHECK(legacy_got.writes_memory); // legacy record must default conservatively to true
        shader_binary_free(&legacy_got);
        shader_binary_free(&wm_false);
        shader_binary_free(&wm_true);
        shader_cache_close();
        remove_tree(compat_root);
    }

    // Verify programs.idx sidecar crash-safety and self-healing:
    // (1) missing programs.idx (upgrade of existing pack),
    // (2) truncated programs.idx tail,
    // (3) corrupt mid-file programs.idx record,
    // (4) external replacement of programs.pack (anchor mismatch -> full rebuild).
    {
        wchar_t idx_root[MAX_PATH], idx_path[MAX_PATH], pack_path[MAX_PATH];
        _snwprintf(idx_root, MAX_PATH, L"%s_idx", root);
        remove_tree(idx_root);
        CHECK(shader_cache_open(idx_root, 0x888ull));
        ShaderBinary bins[4] = {};
        for (u32 i = 0; i < 4; i++) {
            make_binary(&bins[i], 10 + i);
            CHECK(shader_cache_store(0xF000ull + i, 256 + i, bins[i]));
        }
        _snwprintf(idx_path, MAX_PATH, L"%sprograms.idx", shader_cache_folder());
        _snwprintf(pack_path, MAX_PATH, L"%sprograms.pack", shader_cache_folder());
        shader_cache_close();

        // Normal reopen via programs.idx
        CHECK(shader_cache_open(idx_root, 0x888ull));
        for (u32 i = 0; i < 4; i++)
            CHECK(load_matches(0xF000ull + i, 256 + i, bins[i]));
        shader_cache_close();

        // (1) Missing programs.idx: must rebuild seamlessly from programs.pack
        CHECK(DeleteFileW(idx_path));
        CHECK(shader_cache_open(idx_root, 0x888ull));
        for (u32 i = 0; i < 4; i++)
            CHECK(load_matches(0xF000ull + i, 256 + i, bins[i]));
        shader_cache_close();
        CHECK(GetFileAttributesW(idx_path) != INVALID_FILE_ATTRIBUTES);

        // (2) Truncated programs.idx (cut 40 bytes off end -> drops >=1 record, healed by tail scan)
        {
            HANDLE f = CreateFileW(idx_path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            CHECK(f != INVALID_HANDLE_VALUE);
            if (f != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER sz = {};
                CHECK(GetFileSizeEx(f, &sz) && sz.QuadPart > 48);
                sz.QuadPart -= 40;
                CHECK(SetFilePointerEx(f, sz, nullptr, FILE_BEGIN) && SetEndOfFile(f));
                CloseHandle(f);
            }
        }
        CHECK(shader_cache_open(idx_root, 0x888ull));
        for (u32 i = 0; i < 4; i++)
            CHECK(load_matches(0xF000ull + i, 256 + i, bins[i]));
        shader_cache_close();

        // (3) Corrupt mid-file record in programs.idx (record #2 offset flipped)
        {
            HANDLE f = CreateFileW(idx_path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            CHECK(f != INVALID_HANDLE_VALUE);
            if (f != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER at = {};
                at.QuadPart = 16 + 32 * 2 + 8;
                u8 b = 0;
                DWORD n = 0;
                CHECK(SetFilePointerEx(f, at, nullptr, FILE_BEGIN) && ReadFile(f, &b, 1, &n, nullptr) && n == 1);
                b ^= 0xFF;
                CHECK(SetFilePointerEx(f, at, nullptr, FILE_BEGIN) && WriteFile(f, &b, 1, &n, nullptr) && n == 1);
                CloseHandle(f);
            }
        }
        CHECK(shader_cache_open(idx_root, 0x888ull));
        for (u32 i = 0; i < 4; i++)
            CHECK(load_matches(0xF000ull + i, 256 + i, bins[i]));
        shader_cache_close();

        // (4) Anchor mismatch: swap programs.pack with a different 4-record pack while keeping old programs.idx
        wchar_t alt_root[MAX_PATH], alt_pack[MAX_PATH];
        _snwprintf(alt_root, MAX_PATH, L"%s_idx_alt", root);
        remove_tree(alt_root);
        CHECK(shader_cache_open(alt_root, 0x888ull));
        ShaderBinary alt_bins[4] = {};
        for (u32 i = 0; i < 4; i++) {
            make_binary(&alt_bins[i], 50 + i);
            CHECK(shader_cache_store(0xE100ull + i, 512 + i, alt_bins[i]));
        }
        _snwprintf(alt_pack, MAX_PATH, L"%sprograms.pack", shader_cache_folder());
        shader_cache_close();
        CHECK(CopyFileW(alt_pack, pack_path, FALSE));
        CHECK(shader_cache_open(idx_root, 0x888ull));
        for (u32 i = 0; i < 4; i++) {
            CHECK(load_matches(0xE100ull + i, 512 + i, alt_bins[i]));
            ShaderBinary miss = {};
            CHECK(!shader_cache_load(0xF000ull + i, 256 + i, &miss));
        }
        shader_cache_close();

        // (5) Read-only reopen after replacement must also see alt_bins cleanly.
        CHECK(shader_cache_open(idx_root, 0x888ull, false));
        for (u32 i = 0; i < 4; i++)
            CHECK(load_matches(0xE100ull + i, 512 + i, alt_bins[i]));
        shader_cache_close();

        for (u32 i = 0; i < 4; i++) {
            shader_binary_free(&bins[i]);
            shader_binary_free(&alt_bins[i]);
        }
        remove_tree(alt_root);
        remove_tree(idx_root);
    }
}


