// Game saves on disk (hle/xgameruntime/game_save_store): updates round-trip; an update replaces some
// blobs and keeps the rest; a broken newer version doesn't displace the last complete one; a version
// of another container in the folder is never taken; deleting removes the container; containers of
// the older layout are converted; the folder names are the ones other layers use.

#include <stdio.h>
#include <string.h>
#include <windows.h>

#include "hle/xgameruntime/game_save_store.h"
#include "test.h"

static void remove_tree(const wchar_t* dir) {
    wchar_t pattern[SAVE_PATH_MAX];
    _snwprintf(pattern, SAVE_PATH_MAX, L"%s\\*", dir);
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
                continue;
            wchar_t path[SAVE_PATH_MAX];
            _snwprintf(path, SAVE_PATH_MAX, L"%s\\%s", dir, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                remove_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(dir);
}

static void write(const wchar_t* path, const void* data, usize size) {
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    DWORD written = 0;
    if (size)
        WriteFile(f, data, (DWORD)size, &written, nullptr);
    CloseHandle(f);
}

static bool exists(const wchar_t* path) {
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

static SaveChange put(const char* name, const char* data) {
    SaveChange c = {};
    c.name = (char*)name;
    c.data = (u8*)data;
    c.size = strlen(data);
    return c;
}

// The data of blob `name` of container `name` in `dir` ("" if missing).
static bool blob_is(const wchar_t* dir, const char* container, const char* name, const char* expected) {
    SaveContainer c;
    if (save_container_read(dir, container, &c) != S_OK)
        return false;
    bool same = false;
    for (u32 i = 0; i < c.blobs.count; i++) {
        if (strcmp(c.blobs[i].name, name) != 0)
            continue;
        char data[256] = {};
        same = c.blobs[i].size == strlen(expected) && c.blobs[i].size < sizeof(data) &&
               save_read_blob(&c, i, (u8*)data) == S_OK && strcmp(data, expected) == 0;
    }
    save_container_free(&c);
    return same;
}

void test_game_save() {
    wchar_t temp[MAX_PATH], saves[SAVE_PATH_MAX];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(saves, SAVE_PATH_MAX, L"\\\\?\\%ssludgemu_save_test_%lu\\", temp, GetCurrentProcessId());
    remove_tree(saves);
    CreateDirectoryW(saves, nullptr);

    CHECK(save_valid_container_name("Player"));
    CHECK(save_valid_container_name("slots/a_1/save-2.dat"));
    CHECK(!save_valid_container_name(""));
    CHECK(!save_valid_container_name("a b"));
    CHECK(!save_valid_container_name("dir-x/file"));
    CHECK(!save_valid_container_name("file."));
    CHECK(!save_valid_container_name("a..b"));

    wchar_t root[SAVE_PATH_MAX];
    CHECK(save_open_provider(saves, 0x0009000000000001ull, "", root, SAVE_PATH_MAX));
    wchar_t expected_root[SAVE_PATH_MAX];
    _snwprintf(expected_root, SAVE_PATH_MAX, L"%s0009000000000001\\default\\", saves);
    CHECK(wcscmp(root, expected_root) == 0);

    // Folder names: the readable part, '~', then FNV-1a 64 of the exact name.
    wchar_t dir[SAVE_PATH_MAX], expected_dir[SAVE_PATH_MAX];
    save_container_dir(root, "Player", dir, SAVE_PATH_MAX);
    _snwprintf(expected_dir, SAVE_PATH_MAX, L"%sPlayer~333dc56ddffd8ea0", root);
    CHECK(wcscmp(dir, expected_dir) == 0);

    SaveContainer c;
    CHECK(save_container_read(dir, "Player", &c) == S_FALSE);

    // A first update, then one that changes a blob, deletes one and keeps one.
    SaveChange first[] = {put("checkpoint", "one"), put("stats", "s1"), put("extra", "x")};
    CHECK(save_submit(dir, "Player", "Story", first, 3) == S_OK);
    CHECK(blob_is(dir, "Player", "checkpoint", "one"));
    SaveChange second[3] = {put("checkpoint", "two"), {}, put("new", "n")};
    second[1].name = (char*)"extra";
    second[1].erase = true;
    CHECK(save_submit(dir, "Player", nullptr, second, 3) == S_OK);
    CHECK(blob_is(dir, "Player", "checkpoint", "two"));
    CHECK(blob_is(dir, "Player", "stats", "s1"));
    CHECK(blob_is(dir, "Player", "new", "n"));
    if (save_container_read(dir, "Player", &c) == S_OK) {
        CHECK(c.blobs.count == 3);
        CHECK(strcmp(c.display, "Story") == 0); // kept
        CHECK(c.highest == 2);
        save_container_free(&c);
    } else {
        CHECK(false);
    }
    wchar_t path[SAVE_PATH_MAX];
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v1", dir);
    CHECK(!exists(path)); // the old version goes

    // Broken newer versions (a torn manifest, a missing blob, another container's version) don't
    // displace the last complete one, and keep their numbers.
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v3", dir);
    CreateDirectoryW(path, nullptr);
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v3\\manifest", dir);
    write(path, "torn", 4);
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v4", dir);
    CreateDirectoryW(path, nullptr);
    static const u8 missing_blob[] = {6, 0, 0, 0, 'P', 'l', 'a', 'y', 'e', 'r', 0, 0, 0, 0, 1, 0, 0, 0, 'b'};
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v4\\manifest", dir);
    write(path, missing_blob, sizeof(missing_blob));
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v5", dir);
    CreateDirectoryW(path, nullptr);
    static const u8 other[] = {5, 0, 0, 0, 'O', 't', 'h', 'e', 'r', 0, 0, 0, 0};
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v5\\manifest", dir);
    write(path, other, sizeof(other));
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v6.new", dir);
    CreateDirectoryW(path, nullptr);
    CHECK(blob_is(dir, "Player", "checkpoint", "two"));
    CHECK(!exists(path)); // unfinished versions are removed
    SaveChange third[] = {put("checkpoint", "three")};
    CHECK(save_submit(dir, "Player", nullptr, third, 1) == S_OK);
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\v6\\manifest", dir);
    CHECK(exists(path));
    CHECK(blob_is(dir, "Player", "checkpoint", "three"));
    CHECK(blob_is(dir, "Player", "stats", "s1"));

    // Too big for one update.
    static u8 big[1];
    SaveChange huge = {(char*)"huge", big, SAVE_UPDATE_MAX + 1, false};
    CHECK(save_submit(dir, "Player", nullptr, &huge, 1) == E_SAVE_UPDATE_TOO_BIG);

    // Listing and deleting.
    wchar_t dir2[SAVE_PATH_MAX];
    save_container_dir(root, "slots/b", dir2, SAVE_PATH_MAX);
    SaveChange slot[] = {put("data", "b")};
    CHECK(save_submit(dir2, "slots/b", "B", slot, 1) == S_OK);
    Array<SaveContainer> list = {};
    save_list(root, &list);
    CHECK(list.count == 2 && strcmp(list[0].name, "Player") == 0 && strcmp(list[1].name, "slots/b") == 0);
    save_list_free(&list);
    CHECK(save_delete(root, "slots/b") == S_OK);
    CHECK(!exists(dir2));
    CHECK(save_delete(root, "slots/b") == S_OK);
    CHECK(save_remaining(root) > 0 && save_remaining(root) <= SAVE_QUOTA);

    // The older layout: a folder named by the encoded name, blobs named the same way, a display file.
    wchar_t old[SAVE_PATH_MAX];
    _snwprintf(old, SAVE_PATH_MAX, L"%sOld%%2Fslot", root);
    CreateDirectoryW(old, nullptr);
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\.display", old);
    write(path, "Old", 3);
    _snwprintf(path, SAVE_PATH_MAX, L"%s\\blob%%2E1", old);
    write(path, "old data", 8);
    CHECK(save_open_provider(saves, 0x0009000000000001ull, nullptr, root, SAVE_PATH_MAX));
    CHECK(!exists(old));
    save_container_dir(root, "Old/slot", dir2, SAVE_PATH_MAX);
    CHECK(blob_is(dir2, "Old/slot", "blob.1", "old data"));

    remove_tree(saves);
}
