#include "core/vfs.h"

#include <stdio.h>
#include <windows.h>

#include "core/title.h"

static bool is_separator(wchar_t c) {
    return c == L'\\' || c == L'/';
}

// A console drive kept in the title's data folder.
struct DataDrive {
    const wchar_t* name;
    INIT_ONCE once;
    wchar_t dir[MAX_PATH];
};
static DataDrive g_temp = {L"temp", INIT_ONCE_STATIC_INIT, {}};
static DataDrive g_scratch = {L"scratch", INIT_ONCE_STATIC_INIT, {}};
static DataDrive g_storage = {L"storage", INIT_ONCE_STATIC_INIT, {}};

static BOOL CALLBACK init_data_drive(INIT_ONCE*, void* param, void**) {
    DataDrive* drive = (DataDrive*)param;
    if (!title_data_dir(drive->name, drive->dir, MAX_PATH))
        drive->dir[0] = 0;
    return TRUE;
}

static const wchar_t* data_drive_root(DataDrive* drive) {
    InitOnceExecuteOnce(&drive->once, init_data_drive, drive, nullptr);
    return drive->dir[0] ? drive->dir : nullptr;
}

// Titles spell separators either way.
static bool starts_with(const wchar_t* path, const wchar_t* prefix, usize length) {
    for (usize i = 0; i < length; i++)
        if (is_separator(prefix[i]) ? !is_separator(path[i]) : towlower(path[i]) != towlower(prefix[i]))
            return false;
    return length != 0;
}

// The host folder behind the console drive `path` starts with, or null where it names none.
static const wchar_t* drive_root(const wchar_t* path) {
    if (is_separator(path[0]) && !is_separator(path[1]))
        return g_title.dir; // on the current drive, which is the package's
    if (!path[0] || path[1] != L':')
        return nullptr;
    // P: has no host current-directory state. Resolve its drive-relative paths from its root.
    if ((path[0] | 0x20) != L'p' && path[2] && !is_separator(path[2]))
        return nullptr;
    switch (path[0] | 0x20) {
    case L'g':
        return g_title.dir;
    case L't':
        return data_drive_root(&g_temp);
    case L'p':
        return data_drive_root(&g_storage);
    case L'd': {
        if (!g_title.xbox_one)
            return nullptr;
        const wchar_t* root = data_drive_root(&g_scratch);
        // The host has drives of this name too: paths in the package and the title's data are the host's.
        if (!root || starts_with(path, g_title.dir, wcslen(g_title.dir)) ||
            starts_with(path, root, wcslen(root) - wcslen(L"scratch\\")))
            return nullptr;
        return root;
    }
    }
    return nullptr;
}

void vfs_add_on_path(const TitleInfo& add_on, char* out, usize cap) {
    snprintf(out, cap, "G:\\%s", add_on.store_id);
}

// The add-on whose folder on the package's drive `path` (without the drive) is in. Moves `path` past it.
static const TitleInfo* path_add_on(const wchar_t** path) {
    const wchar_t* name = *path;
    while (is_separator(*name))
        name++;
    usize length = wcscspn(name, L"\\/");
    char id[sizeof(TitleInfo::store_id)] = {};
    if (!length || length >= sizeof(id))
        return nullptr;
    for (usize i = 0; i < length; i++)
        id[i] = name[i] < 0x80 ? (char)name[i] : '?';
    const TitleInfo* add_on = title_add_on(id);
    if (add_on)
        *path = name + length;
    return add_on;
}

bool vfs_translate(const wchar_t* path, wchar_t* out, usize cap) {
    const wchar_t* root = drive_root(path);
    if (!root) {
        if (path[0] && (path[0] | 0x20) == L'p' && path[1] == L':')
            return false;
        usize len = wcslen(path);
        if (len + 1 > cap)
            return false;
        memcpy(out, path, (len + 1) * sizeof(wchar_t));
        return true;
    }

    const wchar_t* rest = path + (is_separator(path[0]) ? 0 : 2);
    if (root == g_title.dir)
        if (const TitleInfo* add_on = path_add_on(&rest))
            root = add_on->dir;

    usize n = wcslen(root);
    if (n + 1 > cap)
        return false;
    memcpy(out, root, n * sizeof(wchar_t));
    if (n && is_separator(out[n - 1]))
        n--;

    // Resolve P: components as a volume root, never walking above it into the host title folder.
    if ((path[0] | 0x20) == L'p' && path[1] == L':') {
        usize base = n;
        const wchar_t* p = path + 2;
        while (*p) {
            while (is_separator(*p))
                p++;
            const wchar_t* start = p;
            while (*p && !is_separator(*p))
                p++;
            usize len = p - start;
            if (!len || (len == 1 && start[0] == L'.'))
                continue;
            if (len == 2 && start[0] == L'.' && start[1] == L'.') {
                while (n > base && out[n - 1] != L'\\')
                    n--;
                if (n > base)
                    n--;
                continue;
            }
            // Win32 also normalizes trailing spaces/dots in directory names; reject ambiguous
            // aliases rather than letting an apparent ordinary component become a host traversal.
            if (start[len - 1] == L' ' || start[len - 1] == L'.' || n + len + 2 > cap)
                return false;
            out[n++] = L'\\';
            memcpy(out + n, start, len * sizeof(wchar_t));
            n += len;
        }
        if (n == base || is_separator(path[wcslen(path) - 1])) {
            if (n + 2 > cap)
                return false;
            out[n++] = L'\\';
        }
        out[n] = 0;
        return true;
    }
    for (const wchar_t* p = rest; *p; p++) {
        wchar_t c = is_separator(*p) ? L'\\' : *p;
        if (c == L'\\' && n && out[n - 1] == L'\\')
            continue;
        if (n + 2 > cap)
            return false;
        out[n++] = c;
    }
    out[n] = 0;
    return true;
}
