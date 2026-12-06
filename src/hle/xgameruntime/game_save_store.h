#pragma once

#include <windows.h>

#include "common/array.h"
#include "common/types.h"

// Game saves on disk: the storage behind XGameSave (game_save.cpp).
//
// A provider (one user, one service configuration) is a folder; each container is a folder in it. An
// update is all or nothing, as on console: it writes a complete new version of the container
// (`v<N>.new\`, blobs it doesn't change hard-linked from the previous version), flushes it, and one
// directory rename commits it (`v<N>\`). The highest complete version is the container. A crash
// leaves the old version or the new one, never a mix, and leftovers are removed when next seen.
// Deleting a container renames it away first.
//
// Names are exact: each version's `manifest` holds the container's name, its display name and its
// blob names (blob i is the file `i`), so case, characters the host forbids and reserved device
// names never reach a file name. A container's folder is its name made safe (letters, digits, '-'
// and '_' kept, every other byte "%XX"), cut to 100 characters, then '~' and the 64-bit FNV-1a hash
// of the exact name.
//
// This is the layout other compatibility layers use (derived from larp, GPL-3.0-or-later), so saves
// move between them by copying the folders. Folders of an older layout (a container folder named by
// its encoded name, one file per blob named the same way, a `.display` file) are converted when a
// provider opens.
//
// Not thread safe: game_save.cpp serializes every call.

#define SAVE_PATH_MAX 1024 // wide characters; paths carry the \\?\ prefix

#define SAVE_QUOTA      (256ull << 20) // per user and title
#define SAVE_UPDATE_MAX (16ull << 20)  // bytes one update may write

// The public API's error codes.
#define E_SAVE_INVALID_CONTAINER_NAME ((HRESULT)0x80830001L)
#define E_SAVE_NO_ACCESS              ((HRESULT)0x80830002L)
#define E_SAVE_OUT_OF_LOCAL_STORAGE   ((HRESULT)0x80830003L)
#define E_SAVE_UPDATE_TOO_BIG         ((HRESULT)0x80830005L)
#define E_SAVE_QUOTA_EXCEEDED         ((HRESULT)0x80830006L)
#define E_SAVE_BUFFER_TOO_SMALL       ((HRESULT)0x80830007L)
#define E_SAVE_BLOB_NOT_FOUND         ((HRESULT)0x80830008L)

// Whether `name` is a valid container name: a path part (up to the last '/') of letters, digits, '_'
// and '/', then a file part of letters, digits, '_', '.' and '-' that isn't empty, doesn't end in '.'
// and has no "..", 256 characters at most.
bool save_valid_container_name(const char* name);

// The folder of the provider for user `xuid` and service configuration `config` (null or empty: none)
// under `saves` (with a trailing backslash), created. Converts containers of the older layout.
bool save_open_provider(const wchar_t* saves, u64 xuid, const char* config, wchar_t* root, usize cap);

// The folder of container `name` under provider folder `root` (trailing backslash), without one.
void save_container_dir(const wchar_t* root, const char* name, wchar_t* out, usize cap);

// A blob of a container's current version.
struct SaveBlob {
    char* name;
    u64 size;
};

// What a container holds: its current version.
struct SaveContainer {
    char* name;
    char* display;
    Array<SaveBlob> blobs; // blob i is the file `i` in `version`
    wchar_t version[SAVE_PATH_MAX];
    u64 highest;  // the highest version number in use, readable or not
    s64 modified; // Unix time of the last update
};

void save_container_free(SaveContainer* c);

// The current version of container `name` in folder `dir`. S_FALSE: the container doesn't exist (or
// the folder belongs to another name that hashes alike).
HRESULT save_container_read(const wchar_t* dir, const char* name, SaveContainer* out);

// The containers under provider folder `root`, sorted by name.
void save_list(const wchar_t* root, Array<SaveContainer>* out);
void save_list_free(Array<SaveContainer>* list);

// A change an update makes: a blob written (`data`, `size`) or deleted (`erase`).
struct SaveChange {
    char* name;
    u8* data;
    usize size;
    bool erase;
};

// Applies `changes` (in order) to container `name` in folder `dir` as one new version. `display`:
// the new display name (null: keep it).
HRESULT save_submit(const wchar_t* dir, const char* name, const char* display, const SaveChange* changes,
                    u32 count);

// Deletes container `name` under provider folder `root` (no error if it doesn't exist).
HRESULT save_delete(const wchar_t* root, const char* name);

// Reads blob `index` of container `c` into `out` (`c.blobs[index].size` bytes).
HRESULT save_read_blob(const SaveContainer* c, u32 index, u8* out);

// Bytes the provider folder `root` may still take: the quota left, or less if the disk is fuller.
u64 save_remaining(const wchar_t* root);
