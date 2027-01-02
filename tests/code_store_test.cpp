// The code store: entries round trip, anything that doesn't check out (another key, another ShaderInfo
// layout, damage, truncation) is refused, damaged files are removed so they are written again, entries of
// another layout are left alone, the listing made at open tells what is kept, entries in use stay fresh,
// and entries unused for long (counted from the store's last use) are pruned.

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "gpu/code_store.h"
#include "test.h"

static void make_info(ShaderInfo* info, u32 seed) {
    memset(info, 0, sizeof(*info));
    info->stage = SHADER_COMPUTE;
    info->user_sgprs = (u8)(4 + seed);
    info->parameter_count = 2;
    info->wave_size = 64;
    info->parameters[1].kind = USER_DATA_RESOURCE_TABLE;
    info->parameters[1].ranges[3].count = 77 + seed;
    info->threads[0] = 64;
    info->threads[1] = 1;
    info->threads[2] = 1;
    info->lds_bytes = 4096;
    info->ps_input_param[31] = 9;
    info->gfx7_uses = 1; // the last field: the whole structure is stored
}

static void make_code(u8* code, u32 size, u32 seed) {
    for (u32 i = 0; i < size; i++)
        code[i] = (u8)(i * 13 + seed);
}

static void test_entries() {
    // The layout of the entries users have. If this fails, a change to ShaderInfo makes every one of them
    // unreadable, and all their pipelines compile again in play: add fields at its end instead.
    CHECK(code_store_info_layout() == 0xaf83679589ef3b03ull);

    const u64 key = 0x0123456789ABCDEFull;
    ShaderInfo info, got_info;
    make_info(&info, 1);
    u8 code[300];
    make_code(code, sizeof(code), 1);
    usize bytes = code_entry_bytes(info, sizeof(code));
    CHECK(bytes == CODE_STORE_HEADER_BYTES + sizeof(ShaderInfo) + sizeof(code));
    u8* entry = (u8*)malloc(bytes + 1);
    CHECK(code_entry_encode(key, code, sizeof(code), info, entry) == bytes);

    const u8* got_code = nullptr;
    u32 got_size = 0;
    CHECK(code_entry_decode(entry, bytes, key, &got_code, &got_size, &got_info));
    CHECK(got_size == sizeof(code) && got_code && memcmp(got_code, code, sizeof(code)) == 0);
    CHECK(memcmp(&got_info, &info, sizeof(info)) == 0);

    // Another program's key.
    CHECK(!code_entry_decode(entry, bytes, key + 1, &got_code, &got_size, &got_info));
    // Truncated anywhere, or with a byte too many.
    bool refused = true;
    for (usize cut = 1; cut < bytes; cut += 37)
        refused &= !code_entry_decode(entry, bytes - cut, key, &got_code, &got_size, &got_info);
    CHECK(refused);
    entry[bytes] = 0;
    CHECK(!code_entry_decode(entry, bytes + 1, key, &got_code, &got_size, &got_info));
    // A flipped byte anywhere: in the header (magic, format, key, layout, sizes, checksum), the ShaderInfo
    // or the code.
    refused = true;
    for (usize at = 0; at < bytes; at += 7) {
        entry[at] ^= 0x20;
        refused &= !code_entry_decode(entry, bytes, key, &got_code, &got_size, &got_info);
        entry[at] ^= 0x20;
    }
    CHECK(refused);
    // Another ShaderInfo layout (the layout is at bytes 16-23 of the header; not in the checksum).
    entry[16] ^= 1;
    CHECK(!code_entry_decode(entry, bytes, key, &got_code, &got_size, &got_info));
    entry[16] ^= 1;
    CHECK(code_entry_decode(entry, bytes, key, &got_code, &got_size, &got_info));
    free(entry);
}

// Fields added past the base count only where they are set.
static void test_added_fields() {
    static u8 info[SHADER_INFO_BASE_BYTES + 8];
    memset(info, 1, SHADER_INFO_BASE_BYTES);
    CHECK(code_store_info_bytes(info, SHADER_INFO_BASE_BYTES) == SHADER_INFO_BASE_BYTES);
    CHECK(code_store_info_bytes(info, sizeof(info)) == SHADER_INFO_BASE_BYTES);
    info[sizeof(info) - 1] = 1;
    CHECK(code_store_info_bytes(info, sizeof(info)) == sizeof(info));
}

static void test_names() {
    u64 key = 0, tag = 0;
    CHECK(code_entry_parse_name(L"0123456789abcdef.FEDCBA9876543210.code", &key, &tag));
    CHECK(key == 0x0123456789ABCDEFull && tag == 0xFEDCBA9876543210ull);
    CHECK(!code_entry_parse_name(L"0123456789abcdef.code", &key, &tag)); // no tag
    CHECK(!code_entry_parse_name(L"0123456789abcdef.FEDCBA9876543210.code.1.2.tmp", &key, &tag));
    CHECK(!code_entry_parse_name(L"0123456789abcdeg.FEDCBA9876543210.code", &key, &tag));
    CHECK(!code_entry_parse_name(L"0123456789abcdef_FEDCBA9876543210.code", &key, &tag));
    CHECK(!code_entry_parse_name(L"0123456789abcdef.FEDCBA9876543210.prog", &key, &tag));
    CHECK(code_store_tag() == code_store_tag() && code_store_tag() != code_store_info_layout());

    // Aging counts back from the store's last use, not from now.
    const u64 day = 24ull * 3600 * 10000000ull;
    CHECK(code_store_cutoff(100 * day, 30) == 70 * day);
    CHECK(code_store_cutoff(10 * day, 30) == 0);
    CHECK(code_store_cutoff(0, 30) == 0);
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

static u64 now_filetime() {
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    return ((u64)now.dwHighDateTime << 32) | now.dwLowDateTime;
}

// Dates a file's last write `seconds` back.
static void set_written_ago(const wchar_t* path, u64 seconds) {
    HANDLE h =
        CreateFileW(path, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    if (h == INVALID_HANDLE_VALUE)
        return;
    u64 t = now_filetime() - seconds * 10000000ull;
    FILETIME then = {(DWORD)t, (DWORD)(t >> 32)};
    CHECK(SetFileTime(h, nullptr, nullptr, &then));
    CloseHandle(h);
}

static u64 written_ago_seconds(const wchar_t* path) {
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &a))
        return ~0ull;
    u64 written = ((u64)a.ftLastWriteTime.dwHighDateTime << 32) | a.ftLastWriteTime.dwLowDateTime;
    u64 now = now_filetime();
    return now > written ? (now - written) / 10000000ull : 0;
}

static bool exists(const wchar_t* path) {
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

// Flips the byte at `at` of a file, or cuts `cut` bytes off its end.
static bool damage_file(const wchar_t* path, u32 at, u32 cut) {
    HANDLE f = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    bool ok = true;
    if (cut) {
        LARGE_INTEGER size, end;
        ok = GetFileSizeEx(f, &size) != 0;
        end.QuadPart = size.QuadPart - cut;
        ok = ok && SetFilePointerEx(f, end, nullptr, FILE_BEGIN) && SetEndOfFile(f);
    } else {
        LARGE_INTEGER pos;
        pos.QuadPart = at;
        u8 byte = 0;
        DWORD n = 0;
        ok = SetFilePointerEx(f, pos, nullptr, FILE_BEGIN) && ReadFile(f, &byte, 1, &n, nullptr) && n == 1;
        byte ^= 0x08;
        ok = ok && SetFilePointerEx(f, pos, nullptr, FILE_BEGIN) && WriteFile(f, &byte, 1, &n, nullptr) &&
             n == 1;
    }
    CloseHandle(f);
    return ok;
}

static bool get_matches(u64 key, const u8* code, u32 size, const ShaderInfo& info) {
    u8* got = nullptr;
    u32 got_size = 0;
    ShaderInfo got_info;
    if (!code_store_get(key, &got, &got_size, &got_info))
        return false;
    bool same =
        got_size == size && memcmp(got, code, size) == 0 && memcmp(&got_info, &info, sizeof(info)) == 0;
    free(got);
    return same;
}

static void test_files() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], folder[MAX_PATH], path_a[MAX_PATH], path_b[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_code_test_%lu\\", temp, GetCurrentProcessId());
    _snwprintf(folder, MAX_PATH, L"%scode", root);
    remove_tree(folder);
    RemoveDirectoryW(root);
    CHECK(CreateDirectoryW(root, nullptr));
    const u64 key_a = 0xA1, key_b = 0xB2, key_c = 0xC3;
    const unsigned long long tag = code_store_tag();
    _snwprintf(path_a, MAX_PATH, L"%scode\\%016llx.%016llx.code", root, (unsigned long long)key_a, tag);
    _snwprintf(path_b, MAX_PATH, L"%scode\\%016llx.%016llx.code", root, (unsigned long long)key_b, tag);
    ShaderInfo info_a, info_b;
    make_info(&info_a, 1);
    make_info(&info_b, 2);
    u8 code_a[200], code_b[4000];
    make_code(code_a, sizeof(code_a), 1);
    make_code(code_b, sizeof(code_b), 2);

    // Closed: everything misses.
    u8* got = nullptr;
    u32 got_size = 0;
    ShaderInfo got_info;
    CHECK(!code_store_get(key_a, &got, &got_size, &got_info));
    CHECK(code_store_put(key_a, code_a, sizeof(code_a), info_a) == CODE_PUT_FAILED);
    wchar_t no_separator[MAX_PATH];
    _snwprintf(no_separator, MAX_PATH, L"%ssludgemu_code_test_%lu", temp, GetCurrentProcessId());
    CHECK(!code_store_open(no_separator, 30)); // the root ends with a separator
    CHECK(code_store_known(key_a) == CODE_UNKNOWN && !code_store_touch(key_a));

    // Round trip; a second put finds it there.
    CHECK(code_store_open(root, 30));
    CHECK(code_store_known(key_a) == CODE_UNKNOWN);
    CHECK(!code_store_get(key_a, &got, &got_size, &got_info));
    CHECK(!code_store_touch(key_a));
    CHECK(code_store_put(key_a, code_a, sizeof(code_a), info_a) == CODE_PUT_WRITTEN);
    CHECK(code_store_put(key_a, code_a, sizeof(code_a), info_a) == CODE_PUT_PRESENT);
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_WRITTEN);
    CHECK(get_matches(key_a, code_a, sizeof(code_a), info_a));
    CHECK(get_matches(key_b, code_b, sizeof(code_b), info_b));
    CHECK(!get_matches(key_a, code_b, sizeof(code_b), info_b));

    // A damaged entry is refused and removed, so the next put writes it again.
    CHECK(damage_file(path_b, CODE_STORE_HEADER_BYTES + sizeof(ShaderInfo) + 100, 0));
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_PRESENT); // by its header
    CHECK(!code_store_get(key_b, &got, &got_size, &got_info));
    CHECK(!exists(path_b));
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_WRITTEN);
    CHECK(get_matches(key_b, code_b, sizeof(code_b), info_b));
    // A truncated one (an interrupted copy) isn't taken for present: written again.
    CHECK(damage_file(path_b, 0, 10));
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_WRITTEN);
    CHECK(get_matches(key_b, code_b, sizeof(code_b), info_b));
    // A damaged header: not present either.
    CHECK(damage_file(path_b, 9, 0)); // in the key
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_WRITTEN);
    CHECK(get_matches(key_b, code_b, sizeof(code_b), info_b));

    // In use: an entry not refreshed for days is refreshed by a put or a touch; a recent one is left
    // alone.
    set_written_ago(path_a, 3 * 24 * 3600ull);
    CHECK(code_store_put(key_a, code_a, sizeof(code_a), info_a) == CODE_PUT_PRESENT);
    CHECK(written_ago_seconds(path_a) < 600);
    set_written_ago(path_a, 3600);
    CHECK(code_store_put(key_a, code_a, sizeof(code_a), info_a) == CODE_PUT_PRESENT);
    CHECK(written_ago_seconds(path_a) >= 3000);
    set_written_ago(path_a, 3 * 24 * 3600ull);
    CHECK(code_store_touch(key_a));
    CHECK(written_ago_seconds(path_a) < 600);

    // Another build's entry of the same program (another ShaderInfo layout or format): never read,
    // replaced or deleted by this one.
    wchar_t foreign[MAX_PATH];
    _snwprintf(foreign, MAX_PATH, L"%scode\\%016llx.%016llx.code", root, (unsigned long long)key_c, tag ^ 1);
    CHECK(CopyFileW(path_a, foreign, FALSE));
    CHECK(!code_store_get(key_c, &got, &got_size, &got_info));
    CHECK(exists(foreign));

    // The listing made at open: what is kept, and what is due a refresh; the other build's entry isn't.
    set_written_ago(path_b, 2 * 24 * 3600ull);
    set_written_ago(path_a, 60);
    code_store_close();
    CHECK(code_store_open(root, 30));
    CHECK(code_store_known(key_a) == CODE_KNOWN && code_store_has(key_a));
    CHECK(code_store_known(key_b) == CODE_KNOWN_STALE && code_store_has(key_b));
    CHECK(code_store_known(key_c) == CODE_UNKNOWN && !code_store_has(key_c));
    CHECK(code_store_known(0) == CODE_UNKNOWN && code_store_known(~0ull) == CODE_UNKNOWN);

    // Pruning: entries unused for longer go, and temporary files left by interrupted writes.
    wchar_t stale_temp[MAX_PATH], fresh_temp[MAX_PATH];
    _snwprintf(stale_temp, MAX_PATH, L"%scode\\00000000000000c3.1.2.tmp", root);
    _snwprintf(fresh_temp, MAX_PATH, L"%scode\\00000000000000c4.1.2.tmp", root);
    HANDLE t1 = CreateFileW(stale_temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    HANDLE t2 = CreateFileW(fresh_temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    CHECK(t1 != INVALID_HANDLE_VALUE && t2 != INVALID_HANDLE_VALUE);
    CloseHandle(t1);
    CloseHandle(t2);
    set_written_ago(stale_temp, 2 * 24 * 3600ull);
    CHECK(code_store_prune(30) == 0);
    CHECK(!exists(stale_temp) && exists(fresh_temp)); // a write may still be running into it
    set_written_ago(path_b, 31 * 24 * 3600ull);
    set_written_ago(foreign, 40 * 24 * 3600ull);
    // Past its age: not listed, though still on disk until pruned.
    code_store_close();
    CHECK(code_store_open(root, 30));
    CHECK(code_store_known(key_b) == CODE_UNKNOWN && code_store_known(key_a) == CODE_KNOWN);
    CHECK(code_store_prune(30) == 2); // any layout ages out
    CHECK(!exists(path_b) && exists(path_a) && !exists(foreign));
    CHECK(!code_store_get(key_b, &got, &got_size, &got_info));
    CHECK(get_matches(key_a, code_a, sizeof(code_a), info_a));

    // After a long break nothing is pruned: age counts from the store's last use.
    CHECK(code_store_put(key_b, code_b, sizeof(code_b), info_b) == CODE_PUT_WRITTEN);
    set_written_ago(path_a, 90 * 24 * 3600ull);
    set_written_ago(path_b, 70 * 24 * 3600ull);
    code_store_close();
    CHECK(code_store_open(root, 30));
    CHECK(code_store_known(key_a) == CODE_KNOWN_STALE && code_store_known(key_b) == CODE_KNOWN_STALE);
    CHECK(code_store_prune(30) == 0);
    CHECK(exists(path_a) && exists(path_b));
    // Once the store is used again, what wasn't used in the month before goes.
    set_written_ago(path_b, 0);
    set_written_ago(path_a, 31 * 24 * 3600ull);
    CHECK(code_store_prune(30) == 1);
    CHECK(!exists(path_a) && exists(path_b));
    code_store_close();
    CHECK(!code_store_get(key_b, &got, &got_size, &got_info));
    CHECK(code_store_known(key_b) == CODE_UNKNOWN);
    remove_tree(folder);
    RemoveDirectoryW(root);
}

// Graphics programs: every stage's fields of ShaderInfo come back as they went in (a pixel program's
// interpolation inputs, export formats and links to vertex exports; a vertex program's input layout and
// fetch registers; a mesh program's limits), through the store's files.
static void test_graphics_entries() {
    ShaderInfo infos[3];
    for (u32 i = 0; i < 3; i++) {
        memset(&infos[i], 0, sizeof(infos[i]));
        infos[i].user_sgprs = (u8)(6 + i);
        infos[i].parameter_count = 1;
        infos[i].parameters[0].kind = USER_DATA_RESOURCE_TABLE;
        infos[i].vs_out_cntl = 0x00400101u + i;
    }
    ShaderInfo& ps = infos[0];
    ps.stage = SHADER_PIXEL;
    ps.ps_input_addr = 0x0302;
    ps.ps_color_format = 0x4141;
    ps.ps_input_param[0] = 3;
    ps.ps_input_param[5] = 1;
    ps.flat_remap[2] = 7;
    ShaderInfo& vs = infos[1];
    vs.stage = SHADER_VERTEX;
    vs.element_count = 3;
    vs.elements[2] = {1, 24, 28};
    vs.fetch_vgpr[2] = 12;
    vs.fetch_components[2] = 4;
    ShaderInfo& ms = infos[2];
    ms.stage = SHADER_MESH;
    ms.user_sgpr_first = 8;
    ms.wave_size = 64;
    ms.lds_bytes = 3584;
    ms.mesh_topology = 3;
    ms.mesh_threads = 128;
    ms.mesh_max_vertices = 128;
    ms.mesh_max_primitives = 128;
    ms.mesh_root_end = 17;

    wchar_t temp[MAX_PATH], root[MAX_PATH], folder[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_code_gfx_test_%lu\\", temp, GetCurrentProcessId());
    _snwprintf(folder, MAX_PATH, L"%scode", root);
    remove_tree(folder);
    RemoveDirectoryW(root);
    CHECK(CreateDirectoryW(root, nullptr));
    CHECK(code_store_open(root, 30));
    u8 code[3][200];
    for (u32 i = 0; i < 3; i++) {
        make_code(code[i], sizeof(code[i]), 40 + i);
        CHECK(code_store_put(0x6000 + i, code[i], sizeof(code[i]), infos[i]) == CODE_PUT_WRITTEN);
    }
    code_store_close();
    CHECK(code_store_open(root, 30));
    bool same = true;
    for (u32 i = 0; i < 3; i++) {
        u8* got = nullptr;
        u32 got_size = 0;
        ShaderInfo got_info;
        same &= code_store_has(0x6000 + i) && code_store_get(0x6000 + i, &got, &got_size, &got_info) &&
                got_size == sizeof(code[i]) && memcmp(got, code[i], sizeof(code[i])) == 0 &&
                memcmp(&got_info, &infos[i], sizeof(ShaderInfo)) == 0;
        free(got);
    }
    CHECK(same);
    code_store_close();
    remove_tree(folder);
    RemoveDirectoryW(root);
}

// Verify single-pass directory enumeration preserves newest-entry cutoff across mixed layout tags.
static void test_mixed_tag_cutoff() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], folder[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_code_tag_test_%lu\\", temp, GetCurrentProcessId());
    _snwprintf(folder, MAX_PATH, L"%scode", root);
    remove_tree(folder);
    RemoveDirectoryW(root);
    CHECK(CreateDirectoryW(root, nullptr));
    CHECK(code_store_open(root, 30));

    ShaderInfo info = {};
    info.stage = SHADER_COMPUTE;
    u8 code[64];
    make_code(code, sizeof(code), 9);
    CHECK(code_store_put(0x7001, code, sizeof(code), info) == CODE_PUT_WRITTEN);
    code_store_close();

    // Place a valid-named entry from a DIFFERENT tag with a timestamp 40 days in the future.
    wchar_t other_path[MAX_PATH];
    _snwprintf(other_path, MAX_PATH, L"%s\\%016llx.%016llx.code", folder, 0x7002ull,
               (unsigned long long)(code_store_tag() ^ 0x1234ull));
    HANDLE f = CreateFileW(other_path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    if (f != INVALID_HANDLE_VALUE) {
        FILETIME ft;
        GetSystemTimeAsFileTime(&ft);
        ULARGE_INTEGER u = {{ft.dwLowDateTime, ft.dwHighDateTime}};
        u.QuadPart += 40ull * 24ull * 3600ull * 10000000ull;
        ft.dwLowDateTime = u.LowPart;
        ft.dwHighDateTime = u.HighPart;
        SetFileTime(f, nullptr, nullptr, &ft);
        CloseHandle(f);
    }

    // 0x7001 is now 40 days older than newest (0x7002 of another tag), so max_age_days=30 excludes it!
    CHECK(code_store_open(root, 30));
    CHECK(!code_store_has(0x7001));
    code_store_close();
    // With max_age_days=60, 0x7001 must still be visible.
    CHECK(code_store_open(root, 60));
    CHECK(code_store_has(0x7001));
    code_store_close();

    remove_tree(folder);
    RemoveDirectoryW(root);
}

void test_code_store() {
    test_entries();
    test_added_fields();
    test_names();
    test_files();
    test_graphics_entries();
    test_mixed_tag_cutoff();
}
