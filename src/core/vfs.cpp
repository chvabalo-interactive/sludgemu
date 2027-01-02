#include "core/vfs.h"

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
    usize dir_len;
};
static DataDrive g_temp = {L"temp", INIT_ONCE_STATIC_INIT, {}, 0};
static DataDrive g_scratch = {L"scratch", INIT_ONCE_STATIC_INIT, {}, 0};
static DataDrive g_storage = {L"storage", INIT_ONCE_STATIC_INIT, {}, 0};

static BOOL CALLBACK init_data_drive(INIT_ONCE*, void* param, void**) {
    DataDrive* drive = (DataDrive*)param;
    if (!title_data_dir(drive->name, drive->dir, MAX_PATH)) {
        drive->dir[0] = 0;
        drive->dir_len = 0;
    } else {
        drive->dir_len = wcslen(drive->dir);
    }
    return TRUE;
}

static const wchar_t* data_drive_root(DataDrive* drive, usize* len_out) {
    InitOnceExecuteOnce(&drive->once, init_data_drive, drive, nullptr);
    if (len_out)
        *len_out = drive->dir_len;
    return drive->dir_len ? drive->dir : nullptr;
}

static inline wchar_t fast_wlower(wchar_t c) {
    if (c < 128)
        return (c >= L'A' && c <= L'Z') ? (wchar_t)(c | 0x20) : c;
    return towlower(c);
}

// Titles spell separators either way.
static bool starts_with(const wchar_t* path, const wchar_t* prefix, usize length) {
    for (usize i = 0; i < length; i++)
        if (is_separator(prefix[i]) ? !is_separator(path[i]) : fast_wlower(path[i]) != fast_wlower(prefix[i]))
            return false;
    return length != 0;
}

// The host folder behind the console drive `path` starts with, or null where it names none.
static const wchar_t* drive_root(const wchar_t* path, usize* root_len_out) {
    if (is_separator(path[0]) && !is_separator(path[1])) {
        *root_len_out = wcslen(g_title.dir);
        return g_title.dir; // on the current drive, which is the package's
    }
    if (!path[0] || path[1] != L':')
        return nullptr;
    // P: has no host current-directory state. Resolve its drive-relative paths from its root.
    if ((path[0] | 0x20) != L'p' && path[2] && !is_separator(path[2]))
        return nullptr;
    switch (path[0] | 0x20) {
    case L'g':
        *root_len_out = wcslen(g_title.dir);
        return g_title.dir;
    case L't':
        return data_drive_root(&g_temp, root_len_out);
    case L'p':
        return data_drive_root(&g_storage, root_len_out);
    case L'd': {
        if (!g_title.xbox_one)
            return nullptr;
        usize rlen = 0;
        const wchar_t* root = data_drive_root(&g_scratch, &rlen);
        // The host has drives of this name too: paths in the package and the title's data are the host's.
        const usize k_scratch_len = 8; // wcslen(L"scratch\\")
        if (!root || starts_with(path, g_title.dir, wcslen(g_title.dir)) ||
            (rlen >= k_scratch_len && starts_with(path, root, rlen - k_scratch_len)))
            return nullptr;
        *root_len_out = rlen;
        return root;
    }
    }
    return nullptr;
}

bool vfs_translate(const wchar_t* path, wchar_t* out, usize cap) {
    usize n = 0;
    const wchar_t* root = drive_root(path, &n);
    if (!root) {
        if (path[0] && (path[0] | 0x20) == L'p' && path[1] == L':')
            return false;
        usize len = wcslen(path);
        if (len + 1 > cap)
            return false;
        memcpy(out, path, (len + 1) * sizeof(wchar_t));
        return true;
    }

    if (n + 1 > cap)
        return false;
    memcpy(out, root, n * sizeof(wchar_t));
    if (n && is_separator(out[n - 1]))
        n--;

    // Resolve P: components as a volume root, never walking above it into the host title folder.
    if ((path[0] | 0x20) == L'p' && path[1] == L':') {
        usize base = n;
        const wchar_t* p = path + 2;
        wchar_t last_ch = 0;
        while (*p) {
            while (is_separator(*p)) {
                last_ch = *p++;
            }
            const wchar_t* start = p;
            while (*p && !is_separator(*p))
                p++;
            usize len = p - start;
            if (len)
                last_ch = start[len - 1];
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
        if (n == base || is_separator(last_ch)) {
            if (n + 2 > cap)
                return false;
            out[n++] = L'\\';
        }
        out[n] = 0;
        return true;
    }
    for (const wchar_t* p = path + (is_separator(path[0]) ? 0 : 2); *p; p++) {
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
