#include "gpu/pipeline_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/pipeline_admission.h"
#include "gpu/warm_prefix_certificate.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_notice.h"
#include "gpu/shader_schedule.h"

#define STORE_MAGIC  0x50534c53u // "SLSP"
#define STORE_FORMAT 1u
// No compiled pipeline comes near this; a larger file is damaged.
#define STORE_MAX_FILE (256u << 20)

struct StoreHeader {
    u32 magic;
    u32 format;
    u64 driver;
    u64 key;
    u32 blob_size;
    u32 part_count; // digest parts following the header (0 in files written before digests)
    u64 checksum;   // of the parts and the blob
};

static_assert(sizeof(StoreHeader) == 40, "pipeline store header layout");

struct StorePrefix {
    StoreHeader header;
    u64 parts[PIPELINE_DIGEST_PARTS];
};
static_assert(sizeof(StorePrefix) == 40 + PIPELINE_DIGEST_PARTS * 8, "pipeline store prefix layout");

static struct {
    bool open;
    u64 driver;
    wchar_t folder[MAX_PATH]; // with a trailing backslash
    SRWLOCK lock;
    // The keys held: open addressing, 0 for free slots (keys are never 0).
    u64* keys;
    u32 key_slots; // a power of two, at least twice the keys
    u32 key_count;
    u64 bytes; // of the files held
    volatile long refused;
    volatile long other_descriptions;
    struct DigestEntry* digests; // the digest index (see below)
    u32 digest_slots;            // a power of two, at least twice digest_used
    u32 digest_count;            // descriptions held
    u32 digest_used;             // slots taken, dropped ones included
} g_store = {false, 0, {}, SRWLOCK_INIT, nullptr, 0, 0, 0, 0, 0};

struct DigestEntry {
    u64 parts[PIPELINE_DIGEST_PARTS];
    u64 key;
};

#define HASH_BASIS 0xcbf29ce484222325ull

u64 pipeline_digest_bytes(const void* data, usize size, u64 h) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

u64 pipeline_digest_hash(const void* data, usize size) {
    return pipeline_digest_bytes(data, size, HASH_BASIS);
}

// --- the key set (under g_store.lock) ------------------------------------------------------------------

static u32 slot_of(u64 key, u32 slots) {
    return (u32)((key * 0x9e3779b97f4a7c15ull) >> 32) & (slots - 1);
}

static bool keys_has(u64 key) {
    if (!g_store.key_slots)
        return false;
    for (u32 s = slot_of(key, g_store.key_slots);; s = (s + 1) & (g_store.key_slots - 1)) {
        if (g_store.keys[s] == key)
            return true;
        if (!g_store.keys[s])
            return false;
    }
}

static void keys_insert(u64* keys, u32 slots, u64 key) {
    u32 s = slot_of(key, slots);
    while (keys[s] && keys[s] != key)
        s = (s + 1) & (slots - 1);
    keys[s] = key;
}

static void keys_add(u64 key) {
    if (!key || keys_has(key))
        return;
    if ((g_store.key_count + 1) * 2 > g_store.key_slots) {
        u32 slots = g_store.key_slots ? g_store.key_slots * 2 : 1024;
        u64* keys = (u64*)calloc(slots, sizeof(u64));
        if (!keys)
            return; // only lookups miss: the pipeline is made from its file all the same
        for (u32 i = 0; i < g_store.key_slots; i++)
            if (g_store.keys[i])
                keys_insert(keys, slots, g_store.keys[i]);
        free(g_store.keys);
        g_store.keys = keys;
        g_store.key_slots = slots;
    }
    keys_insert(g_store.keys, g_store.key_slots, key);
    g_store.key_count++;
}

// Removing from open addressing: the key's slot is emptied and the run after it put back.
static void keys_remove(u64 key) {
    if (!keys_has(key))
        return;
    u32 mask = g_store.key_slots - 1;
    u32 s = slot_of(key, g_store.key_slots);
    while (g_store.keys[s] != key)
        s = (s + 1) & mask;
    g_store.keys[s] = 0;
    g_store.key_count--;
    for (u32 n = (s + 1) & mask; g_store.keys[n]; n = (n + 1) & mask) {
        u64 k = g_store.keys[n];
        g_store.keys[n] = 0;
        keys_insert(g_store.keys, g_store.key_slots, k);
    }
}

// --- files ---------------------------------------------------------------------------------------------

static void blob_path(wchar_t* out, u64 key, const wchar_t* suffix) {
    _snwprintf(out, MAX_PATH, L"%s%016llx%s", g_store.folder, (unsigned long long)key, suffix);
    out[MAX_PATH - 1] = 0;
}

static void delete_tree(const wchar_t* folder) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s\\*", folder);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(pattern, &f);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(f.cFileName, L".") || !wcscmp(f.cFileName, L".."))
                continue;
            _snwprintf(path, MAX_PATH, L"%s\\%s", folder, f.cFileName);
            path[MAX_PATH - 1] = 0;
            if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                delete_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    RemoveDirectoryW(folder);
}

static u32 migrate_legacy_generation_store(const wchar_t* gen_folder, const wchar_t* driver_name,
                                           const wchar_t* dest_folder) {
    if (!gen_folder || !gen_folder[0])
        return 0;
    wchar_t legacy_root[MAX_PATH], legacy_dir[MAX_PATH], pattern[MAX_PATH];
    _snwprintf(legacy_root, MAX_PATH, L"%spipelines", gen_folder);
    legacy_root[MAX_PATH - 1] = 0;
    _snwprintf(legacy_dir, MAX_PATH, L"%s\\%s", legacy_root, driver_name);
    legacy_dir[MAX_PATH - 1] = 0;
    DWORD attr = GetFileAttributesW(legacy_dir);
    if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY))
        return 0;
    _snwprintf(pattern, MAX_PATH, L"%s\\*.pso", legacy_dir);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(pattern, &f);
    u32 migrated = 0;
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                continue;
            wchar_t src[MAX_PATH], dst[MAX_PATH];
            _snwprintf(src, MAX_PATH, L"%s\\%s", legacy_dir, f.cFileName);
            src[MAX_PATH - 1] = 0;
            _snwprintf(dst, MAX_PATH, L"%s%s", dest_folder, f.cFileName);
            dst[MAX_PATH - 1] = 0;
            if (MoveFileExW(src, dst, 0)) {
                migrated++;
            } else if (GetLastError() == ERROR_ALREADY_EXISTS) {
                DeleteFileW(src); // shared store already has a newer entry for this key
            }
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    RemoveDirectoryW(legacy_dir);
    RemoveDirectoryW(legacy_root);
    return migrated;
}

// --- the digest index (under g_store.lock) -------------------------------------------------------------
//
// Description parts to one kept key holding that description. Console identities are finer than desktop
// equivalence (translation inputs that leave the DXIL unchanged still key a new pipeline), so the same
// desktop pipeline is often kept under several keys; the index lets a miss on one key reuse another key's
// blob instead of compiling again. Open addressing: key 0 marks a free slot, DIGEST_GONE a dropped one
// (probes go on past it).
#define DIGEST_GONE (~0ull)

static u32 digest_slot_of(const u64* parts, u32 slots) {
    u64 h = 0;
    for (u32 i = 0; i < PIPELINE_DIGEST_PARTS; i++)
        h = (h ^ parts[i]) * 0x9e3779b97f4a7c15ull;
    return (u32)(h >> 32) & (slots - 1);
}

// Return the matching entry, or report the first reusable slot to an inserting caller.
static u32 digest_find_locked(const u64* parts, u32* insert_at = nullptr) {
    if (!g_store.digest_slots)
        return ~0u;
    u32 reusable = ~0u;
    for (u32 s = digest_slot_of(parts, g_store.digest_slots);; s = (s + 1) & (g_store.digest_slots - 1)) {
        const DigestEntry& e = g_store.digests[s];
        if (!e.key) {
            if (insert_at)
                *insert_at = reusable == ~0u ? s : reusable;
            return ~0u;
        }
        if (e.key == DIGEST_GONE) {
            if (reusable == ~0u)
                reusable = s;
        } else if (memcmp(e.parts, parts, sizeof(e.parts)) == 0) {
            return s;
        }
    }
}

static void digest_insert(DigestEntry* table, u32 slots, const u64* parts, u64 key) {
    u32 s = digest_slot_of(parts, slots);
    while (table[s].key)
        s = (s + 1) & (slots - 1);
    memcpy(table[s].parts, parts, sizeof(table[s].parts));
    table[s].key = key;
}

// Whether this is a new description, even when allocation failed (still useful to append it to disk).
static bool digest_add_locked(const u64* parts, u64 key) {
    if (key == DIGEST_GONE)
        return false;
    u32 slot = ~0u;
    if (digest_find_locked(parts, &slot) != ~0u)
        return false; // one key per description is enough
    // Reusing a dropped slot doesn't increase occupancy. Otherwise rebuild at half occupancy;
    // if many slots were dropped, clean the table without doubling it.
    if (slot == ~0u || (!g_store.digests[slot].key && g_store.digest_used == g_store.digest_slots / 2)) {
        u32 slots = g_store.digest_slots;
        if (!slots)
            slots = 1024;
        else if (g_store.digest_count + 1 > slots / 4 + slots / 8)
            slots *= 2;
        DigestEntry* table = (DigestEntry*)calloc(slots, sizeof(DigestEntry));
        if (!table)
            return true;
        for (u32 i = 0; i < g_store.digest_slots; i++)
            if (g_store.digests[i].key && g_store.digests[i].key != DIGEST_GONE)
                digest_insert(table, slots, g_store.digests[i].parts, g_store.digests[i].key);
        free(g_store.digests);
        g_store.digests = table;
        g_store.digest_slots = slots;
        g_store.digest_used = g_store.digest_count + 1;
        digest_insert(table, slots, parts, key);
    } else {
        DigestEntry& entry = g_store.digests[slot];
        g_store.digest_used += entry.key == 0;
        memcpy(entry.parts, parts, sizeof(entry.parts));
        entry.key = key;
    }
    g_store.digest_count++;
    return true;
}

// Drops are rare (blobs the driver refused): a pass over the table finds the key.
static void digest_remove_key_locked(u64 key) {
    if (key == DIGEST_GONE)
        return;
    for (u32 i = 0; i < g_store.digest_slots; i++) {
        if (g_store.digests[i].key == key) {
            g_store.digests[i].key = DIGEST_GONE;
            g_store.digest_count--;
            return;
        }
    }
}

static u64 digest_find(const u64* parts) {
    AcquireSRWLockShared(&g_store.lock);
    u32 s = digest_find_locked(parts);
    u64 key = s != ~0u ? g_store.digests[s].key : 0;
    ReleaseSRWLockShared(&g_store.lock);
    return key;
}

// The index lives in one file beside the blobs. This process and the warm-up helpers append newly
// seen descriptions, so opening the store reads one file instead of every blob's header. Records of
// dropped or replaced files are harmless: the blob's own header is checked before it is used.
struct DigestRecord {
    u64 key;
    u64 parts[PIPELINE_DIGEST_PARTS];
    u64 check; // of key and parts: torn or damaged records are left out
};

static u64 digest_record_check(const DigestRecord& r) {
    return pipeline_digest_bytes(r.parts, sizeof(r.parts), pipeline_digest_bytes(&r.key, 8, HASH_BASIS));
}

static void index_path(wchar_t* out) {
    _snwprintf(out, MAX_PATH, L"%sdigests.idx", g_store.folder);
    out[MAX_PATH - 1] = 0;
}

// Caller holds g_store.lock exclusively (opening the store).
static void read_index_locked() {
    if (!g_store.key_count)
        return;
    wchar_t path[MAX_PATH];
    index_path(path);
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    DigestRecord records[256];
    DWORD got = 0;
    while (ReadFile(f, records, sizeof(records), &got, nullptr) && got >= sizeof(DigestRecord)) {
        for (u32 i = 0; i < got / sizeof(DigestRecord); i++) {
            const DigestRecord& r = records[i];
            // The append log can outlive many of its blobs. Don't checksum records we won't use.
            if (r.key && r.key != DIGEST_GONE && keys_has(r.key) && r.check == digest_record_check(r))
                digest_add_locked(r.parts, r.key);
        }
    }
    CloseHandle(f);
}

// Reuse the append handle across writes. Separate from the in-memory store lock so appending
// doesn't stall readers or makers.
static SRWLOCK g_index_append_lock = SRWLOCK_INIT;
static HANDLE g_index_append = INVALID_HANDLE_VALUE;

static void append_index(u64 key, const u64* parts) {
    DigestRecord r;
    r.key = key;
    memcpy(r.parts, parts, sizeof(r.parts));
    r.check = digest_record_check(r);
    AcquireSRWLockExclusive(&g_index_append_lock);
    if (g_index_append == INVALID_HANDLE_VALUE) {
        wchar_t path[MAX_PATH];
        index_path(path);
        // Append-only: each record lands whole at the end, whichever process makes it.
        g_index_append = CreateFileW(path, FILE_APPEND_DATA,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    DWORD written = 0;
    if (g_index_append != INVALID_HANDLE_VALUE &&
        (!WriteFile(g_index_append, &r, sizeof(r), &written, nullptr) || written != sizeof(r))) {
        CloseHandle(g_index_append);
        g_index_append = INVALID_HANDLE_VALUE;
    }
    ReleaseSRWLockExclusive(&g_index_append_lock);
}

void pipeline_store_open(u64 driver) {
    const wchar_t* cache_root = shader_cache_root();
    if (g_store.open || !cache_root || !cache_root[0] || !driver)
        return;
    wchar_t root[MAX_PATH];
    _snwprintf(root, MAX_PATH, L"%spipelines", cache_root);
    root[MAX_PATH - 1] = 0;
    CreateDirectoryW(root, nullptr);
    // Stores of other drivers: their blobs fit no driver this machine runs any more.
    wchar_t pattern[MAX_PATH], name[32];
    _snwprintf(name, ARRAY_COUNT(name), L"%016llx", (unsigned long long)driver);
    _snwprintf(pattern, MAX_PATH, L"%s\\*", root);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(pattern, &f);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !wcscmp(f.cFileName, L".") ||
                !wcscmp(f.cFileName, L"..") || !wcscmp(f.cFileName, name))
                continue;
            wchar_t old[MAX_PATH];
            _snwprintf(old, MAX_PATH, L"%s\\%s", root, f.cFileName);
            old[MAX_PATH - 1] = 0;
            delete_tree(old);
            LOG_I("gpu", "pipeline store: removed the pipelines of an earlier driver");
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    _snwprintf(g_store.folder, MAX_PATH, L"%s\\%s\\", root, name);
    g_store.folder[MAX_PATH - 1] = 0;
    if (!CreateDirectoryW(g_store.folder, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) {
        LOG_W("gpu", "pipeline store: cannot make its folder (error %lu); pipelines are compiled every run",
              GetLastError());
        return;
    }
    // Migrate any legacy per-generation <generation>\pipelines\<driver>\*.pso into the shared store.
    const wchar_t* gen_folder = shader_cache_folder();
    if (gen_folder && gen_folder[0] && _wcsicmp(gen_folder, cache_root) != 0) {
        u32 migrated = migrate_legacy_generation_store(gen_folder, name, g_store.folder);
        if (migrated)
            LOG_I("gpu", "pipeline store: migrated %u compiled pipelines from legacy generation folder",
                  migrated);
    }
    // The keys held, from the file names; files left half written by a process that died are removed.
    _snwprintf(pattern, MAX_PATH, L"%s*", g_store.folder);
    pattern[MAX_PATH - 1] = 0;
    AcquireSRWLockExclusive(&g_store.lock);
    g_store.driver = driver;
    h = FindFirstFileExW(pattern, FindExInfoBasic, &f, FindExSearchNameMatch, nullptr,
                         FIND_FIRST_EX_LARGE_FETCH);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                continue;
            const wchar_t* name = f.cFileName;
            u64 key = 0;
            bool ok_hex = true;
            for (u32 j = 0; j < 16; j++) {
                wchar_t c = name[j];
                if (c >= L'0' && c <= L'9')
                    key = (key << 4) | (u64)(c - L'0');
                else if (c >= L'a' && c <= L'f')
                    key = (key << 4) | (u64)(c - L'a' + 10);
                else if (c >= L'A' && c <= L'F')
                    key = (key << 4) | (u64)(c - L'A' + 10);
                else {
                    ok_hex = false;
                    break;
                }
            }
            if (ok_hex && !wcscmp(name + 16, L".pso") && key) {
                keys_add(key);
                g_store.bytes += ((u64)f.nFileSizeHigh << 32) | f.nFileSizeLow;
            } else if (wcsstr(name, L".tmp")) {
                wchar_t path[MAX_PATH];
                _snwprintf(path, MAX_PATH, L"%s%s", g_store.folder, name);
                path[MAX_PATH - 1] = 0;
                DeleteFileW(path);
            }
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    read_index_locked();
    g_store.open = true;
    u32 count = g_store.key_count;
    u64 bytes = g_store.bytes;
    ReleaseSRWLockExclusive(&g_store.lock);
    LOG_I("gpu", "pipeline store: %u compiled pipelines kept for this driver (%llu MiB)", count,
          (unsigned long long)(bytes >> 20));
}

static void live_pso_reset();
static void drain_writer();
void pipeline_store_close() {
    drain_writer(); // before freeing the index or changing the folder
    AcquireSRWLockExclusive(&g_index_append_lock);
    if (g_index_append != INVALID_HANDLE_VALUE) {
        CloseHandle(g_index_append);
        g_index_append = INVALID_HANDLE_VALUE;
    }
    ReleaseSRWLockExclusive(&g_index_append_lock);
    AcquireSRWLockExclusive(&g_store.lock);
    g_store.open = false;
    free(g_store.keys);
    g_store.keys = nullptr;
    g_store.key_slots = 0;
    g_store.key_count = 0;
    g_store.bytes = 0;
    free(g_store.digests);
    g_store.digests = nullptr;
    g_store.digest_slots = 0;
    g_store.digest_count = 0;
    g_store.digest_used = 0;
    ReleaseSRWLockExclusive(&g_store.lock);
    live_pso_reset();
}

bool pipeline_store_has(u64 key) {
    AcquireSRWLockShared(&g_store.lock);
    bool has = g_store.open && keys_has(key);
    ReleaseSRWLockShared(&g_store.lock);
    return has;
}

static bool read_digest_prefix(u64 key, u64 out_parts[PIPELINE_DIGEST_PARTS], WarmPrefixStamp* stamp = nullptr) {
    if (!key || !out_parts)
        return false;
    wchar_t path[MAX_PATH];
    u64 driver = 0;
    AcquireSRWLockShared(&g_store.lock);
    bool has = g_store.open && keys_has(key);
    if (has) {
        driver = g_store.driver;
        blob_path(path, key, L".pso");
    }
    ReleaseSRWLockShared(&g_store.lock);
    if (!has)
        return false;
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    StorePrefix prefix;
    DWORD read = 0;
    bool ok = ReadFile(f, &prefix, sizeof(prefix), &read, nullptr) && read == sizeof(prefix);
    WarmPrefixStamp checked = {};
    if (ok && stamp) {
        FILE_ID_INFO id;
        FILE_BASIC_INFO basic;
        FILE_STANDARD_INFO standard;
        if (GetFileInformationByHandleEx(f, FileIdInfo, &id, sizeof(id)) &&
            GetFileInformationByHandleEx(f, FileBasicInfo, &basic, sizeof(basic)) &&
            GetFileInformationByHandleEx(f, FileStandardInfo, &standard, sizeof(standard)) &&
            !standard.Directory && !standard.DeletePending &&
            !(basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            checked.volume = id.VolumeSerialNumber;
            memcpy(&checked.id_lo, id.FileId.Identifier, 8);
            memcpy(&checked.id_hi, id.FileId.Identifier + 8, 8);
            checked.bytes = (u64)standard.EndOfFile.QuadPart;
            checked.created = (u64)basic.CreationTime.QuadPart;
            checked.written = (u64)basic.LastWriteTime.QuadPart;
            checked.changed = (u64)basic.ChangeTime.QuadPart;
        }
    }
    CloseHandle(f);
    if (!ok)
        return false;
    const StoreHeader& h = prefix.header;
    if (h.magic != STORE_MAGIC || h.format != STORE_FORMAT || h.driver != driver || h.key != key ||
        !h.blob_size || h.part_count != PIPELINE_DIGEST_PARTS)
        return false;
    memcpy(out_parts, prefix.parts, sizeof(prefix.parts));
    if (stamp && checked.bytes == sizeof(StorePrefix) + (u64)h.blob_size)
        *stamp = checked;
    return true;
}

bool pipeline_store_read_digest(u64 key, u64 out_parts[PIPELINE_DIGEST_PARTS]) {
    return read_digest_prefix(key, out_parts);
}

bool pipeline_store_has_digest(const PipelineDigest& digest) {
    u64 key = digest_find(digest.parts);
    if (!key)
        return false;
    u64 parts[PIPELINE_DIGEST_PARTS];
    return pipeline_store_read_digest(key, parts) &&
           memcmp(parts, digest.parts, sizeof(parts)) == 0;
}

// --- warm-only validated prefix cache -----------------------------------------------------------------
// A .pso is written whole then atomically renamed. For a sequence of warm-only filter reads, a
// directory identity snapshot avoids a separate file open for every matching blob. A change watch
// invalidates the snapshot if anything mutates during the filter. No assumption is made about a
// filesystem without stable IDs/change times, or about a stale append record. Actual blob loads still
// use the original full checksums, and helper writes happen only after the filter workers have joined.
static_assert(WARM_PREFIX_PARTS == PIPELINE_DIGEST_PARTS);
constexpr u32 WARM_PREFIX_MAGIC = 0x46575053u;
constexpr u32 WARM_PREFIX_FORMAT = 1u;
constexpr u32 WARM_PREFIX_MAX = 1u << 20;
struct WarmPrefixHeader {
    u32 magic, format;
    u64 driver;
    u32 count, reserved;
};
static_assert(sizeof(WarmPrefixHeader) == 24);
struct WarmPrefixEntry {
    WarmPrefixRecord record;
    bool verified;
};
static struct {
    SRWLOCK lock;
    WarmPrefixEntry* entries;
    u32 count;
    u64 driver;
    wchar_t path[MAX_PATH];
    HANDLE watch, event;
    OVERLAPPED ov;
    alignas(DWORD) u8 notifications[8192];
    bool watched;
    bool dirty;
#ifdef SLUDGE_PIPELINE_STORE_TEST
    volatile LONG hits;
#endif
} g_warm_prefix = {SRWLOCK_INIT};

// Entries and watch are stable until all readers join. Once signalled, keep falling back for the phase.
static bool warm_prefix_unchanged() {
    return g_warm_prefix.watched && WaitForSingleObject(g_warm_prefix.event, 0) == WAIT_TIMEOUT;
}

static WarmPrefixEntry* warm_prefix_find(u64 key) {
    u32 lo = 0, hi = g_warm_prefix.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_warm_prefix.entries[mid].record.key < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < g_warm_prefix.count && g_warm_prefix.entries[lo].record.key == key
               ? &g_warm_prefix.entries[lo]
               : nullptr;
}

static int warm_prefix_compare(const void* a, const void* b) {
    u64 x = ((const WarmPrefixEntry*)a)->record.key;
    u64 y = ((const WarmPrefixEntry*)b)->record.key;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void warm_prefix_load() {
    HANDLE f = CreateFileW(g_warm_prefix.path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    WarmPrefixHeader header = {};
    LARGE_INTEGER size;
    DWORD read;
    if (GetFileSizeEx(f, &size) && ReadFile(f, &header, sizeof(header), &read, nullptr) &&
        read == sizeof(header) && header.magic == WARM_PREFIX_MAGIC && header.format == WARM_PREFIX_FORMAT &&
        header.driver == g_warm_prefix.driver && !header.reserved && header.count <= WARM_PREFIX_MAX &&
        size.QuadPart == (LONGLONG)(sizeof(header) + (u64)header.count * sizeof(WarmPrefixRecord))) {
        WarmPrefixRecord records[128];
        u64 previous = 0;
        bool complete = true;
        for (u32 left = header.count; left && complete;) {
            u32 n = left < ARRAY_COUNT(records) ? left : ARRAY_COUNT(records);
            if (!ReadFile(f, records, n * sizeof(records[0]), &read, nullptr) || read != n * sizeof(records[0])) {
                complete = false;
                break;
            }
            for (u32 i = 0; i < n; ++i) {
                const WarmPrefixRecord& r = records[i];
                if (r.key <= previous) { // writer emits strictly sorted, unique keys
                    complete = false;
                    break;
                }
                previous = r.key;
                WarmPrefixEntry* e = warm_prefix_find(r.key);
                if (e && warm_prefix_record_matches(r, header.driver, e->record.key, e->record.stamp)) {
                    e->record = r;
                    e->verified = true;
                }
            }
            left -= n;
        }
        if (!complete) // malformed/truncated/duplicate manifest cannot supply ambiguous entries
            for (u32 i = 0; i < g_warm_prefix.count; ++i)
                g_warm_prefix.entries[i].verified = false;
    }
    CloseHandle(f);
}

// One bulk directory read gives every file's stable identity, size and change time. Reparse points,
// unsupported identity APIs, malformed entries and duplicate numeric names never qualify.
static bool warm_prefix_scan(u32 capacity) {
    HANDLE dir = g_warm_prefix.watch;
    FILE_ID_INFO directory_id = {};
    constexpr u32 buffer_bytes = 64 * 1024;
    u8* buffer = (u8*)malloc(buffer_bytes);
    FILE_BASIC_INFO directory_basic = {};
    wchar_t file_system[16] = {};
    FILE_REMOTE_PROTOCOL_INFO remote = {};
    // Coarse timestamps, synthetic IDs and network/server-delayed metadata do not establish an
    // immutable local store snapshot. Other filesystems keep the original per-file prefix path.
    bool local = GetVolumeInformationByHandleW(dir, nullptr, 0, nullptr, nullptr, nullptr,
                                               file_system, ARRAY_COUNT(file_system)) &&
                 (!_wcsicmp(file_system, L"NTFS") || !_wcsicmp(file_system, L"ReFS")) &&
                 !GetFileInformationByHandleEx(dir, FileRemoteProtocolInfo, &remote, sizeof(remote));
    bool ok = local && buffer && GetFileInformationByHandleEx(dir, FileIdInfo, &directory_id, sizeof(directory_id)) &&
              directory_id.VolumeSerialNumber &&
              GetFileInformationByHandleEx(dir, FileBasicInfo, &directory_basic, sizeof(directory_basic)) &&
              !(directory_basic.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT);
    while (ok) {
        if (!GetFileInformationByHandleEx(dir, FileIdExtdDirectoryInfo, buffer, buffer_bytes)) {
            ok = GetLastError() == ERROR_NO_MORE_FILES;
            break;
        }
        u32 offset = 0;
        for (;;) {
            if (offset > buffer_bytes - offsetof(FILE_ID_EXTD_DIR_INFO, FileName)) {
                ok = false;
                break;
            }
            const auto& d = *(const FILE_ID_EXTD_DIR_INFO*)(buffer + offset);
            if ((usize)d.FileNameLength > buffer_bytes - offset - offsetof(FILE_ID_EXTD_DIR_INFO, FileName)) {
                ok = false;
                break;
            }
            if (!(d.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
                d.FileNameLength == 20 * sizeof(wchar_t) && !wmemcmp(d.FileName + 16, L".pso", 4)) {
                // Only the exact name blob_path() would open can certify the canonical key.
                u64 key = 0;
                bool canonical = true;
                for (u32 j = 0; j < 16; ++j) {
                    wchar_t c = d.FileName[j];
                    if (c >= L'0' && c <= L'9')
                        key = (key << 4) | (u64)(c - L'0');
                    else if (c >= L'a' && c <= L'f')
                        key = (key << 4) | (u64)(c - L'a' + 10);
                    else {
                        canonical = false;
                        break;
                    }
                }
                if (canonical && key && g_warm_prefix.count < capacity) {
                    WarmPrefixStamp stamp = {};
                    stamp.volume = directory_id.VolumeSerialNumber;
                    memcpy(&stamp.id_lo, d.FileId.Identifier, 8);
                    memcpy(&stamp.id_hi, d.FileId.Identifier + 8, 8);
                    stamp.bytes = (u64)d.EndOfFile.QuadPart;
                    stamp.created = (u64)d.CreationTime.QuadPart;
                    stamp.written = (u64)d.LastWriteTime.QuadPart;
                    stamp.changed = (u64)d.ChangeTime.QuadPart;
                    if (warm_prefix_stamp_valid(stamp) && stamp.bytes > sizeof(StorePrefix) &&
                        stamp.bytes <= STORE_MAX_FILE) {
                        WarmPrefixEntry& e = g_warm_prefix.entries[g_warm_prefix.count++];
                        e.record.key = key;
                        e.record.stamp = stamp;
                    }
                }
            }
            if (!d.NextEntryOffset)
                break;
            if (d.NextEntryOffset % 8 || d.NextEntryOffset < offsetof(FILE_ID_EXTD_DIR_INFO, FileName) +
                    d.FileNameLength || d.NextEntryOffset > buffer_bytes - offset) {
                ok = false;
                break;
            }
            offset += d.NextEntryOffset;
        }
    }
    free(buffer);
    if (!ok)
        return false;
    qsort(g_warm_prefix.entries, g_warm_prefix.count, sizeof(WarmPrefixEntry), warm_prefix_compare);
    // Win32 usually uses case-insensitive names. Never choose between duplicate keys on a case-sensitive FS.
    u32 kept = 0;
    for (u32 i = 0; i < g_warm_prefix.count;) {
        u32 next = i + 1;
        while (next < g_warm_prefix.count &&
               g_warm_prefix.entries[next].record.key == g_warm_prefix.entries[i].record.key)
            ++next;
        if (next == i + 1)
            g_warm_prefix.entries[kept++] = g_warm_prefix.entries[i];
        i = next;
    }
    g_warm_prefix.count = kept;
    return true;
}

static void warm_prefix_save() {
    if (!g_warm_prefix.dirty || !warm_prefix_unchanged())
        return;
    WarmPrefixHeader header = {WARM_PREFIX_MAGIC, WARM_PREFIX_FORMAT, g_warm_prefix.driver, 0, 0};
    for (u32 i = 0; i < g_warm_prefix.count; ++i)
        header.count += g_warm_prefix.entries[i].verified;
    if (!header.count)
        return;
    wchar_t temp[MAX_PATH];
    int chars = _snwprintf(temp, MAX_PATH, L"%s.%lu.%lu.tmp", g_warm_prefix.path, GetCurrentProcessId(),
                          GetCurrentThreadId());
    if (chars < 0 || chars >= MAX_PATH)
        return;
    HANDLE f = CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    DWORD written;
    bool ok = WriteFile(f, &header, sizeof(header), &written, nullptr) && written == sizeof(header);
    WarmPrefixRecord records[128];
    u32 n = 0;
    for (u32 i = 0; i < g_warm_prefix.count && ok; ++i) {
        const WarmPrefixEntry& e = g_warm_prefix.entries[i];
        if (e.verified)
            records[n++] = e.record;
        if (n == ARRAY_COUNT(records) || (n && i + 1 == g_warm_prefix.count)) {
            ok = WriteFile(f, records, n * sizeof(records[0]), &written, nullptr) &&
                 written == n * sizeof(records[0]);
            n = 0;
        }
    }
    CloseHandle(f);
    // The temp itself may trigger the directory watch; those stamps were already captured. A concurrent
    // change during persistence is harmless: the next snapshot will reject its old exact stamp.
    ok = ok && MoveFileExW(temp, g_warm_prefix.path, MOVEFILE_REPLACE_EXISTING);
    if (!ok)
        DeleteFileW(temp);
}

bool pipeline_store_warm_prefix_retry_needed() {
    return g_warm_prefix.watched && !warm_prefix_unchanged();
}

void pipeline_store_warm_prefix_end() {
    warm_prefix_save();
    if (g_warm_prefix.watched) {
        CancelIoEx(g_warm_prefix.watch, &g_warm_prefix.ov);
        DWORD transferred;
        GetOverlappedResult(g_warm_prefix.watch, &g_warm_prefix.ov, &transferred, TRUE);
    }
    if (g_warm_prefix.event)
        CloseHandle(g_warm_prefix.event);
    if (g_warm_prefix.watch && g_warm_prefix.watch != INVALID_HANDLE_VALUE)
        CloseHandle(g_warm_prefix.watch);
    free(g_warm_prefix.entries);
    g_warm_prefix.entries = nullptr;
    g_warm_prefix.count = 0;
    g_warm_prefix.watch = g_warm_prefix.event = nullptr;
    g_warm_prefix.watched = g_warm_prefix.dirty = false;
#ifdef SLUDGE_PIPELINE_STORE_TEST
    g_warm_prefix.hits = 0;
#endif
    g_warm_prefix.ov = {};
}

void pipeline_store_warm_prefix_begin() {
    // All-reused phases do not touch the PSO directory. Amortize the directory walk across them.
    if (warm_prefix_unchanged())
        return;
    pipeline_store_warm_prefix_end();
    wchar_t folder[MAX_PATH] = {};
    AcquireSRWLockShared(&g_store.lock);
    u32 capacity = g_store.open ? g_store.key_count : 0;
    if (capacity) {
        wcscpy_s(folder, ARRAY_COUNT(folder), g_store.folder);
        g_warm_prefix.driver = g_store.driver;
    }
    ReleaseSRWLockShared(&g_store.lock);
    if (!capacity || capacity > WARM_PREFIX_MAX)
        return;
    // Allow atomic helpers or a separate generation to add blobs without overflowing our optional snapshot.
    capacity = capacity + 64 > WARM_PREFIX_MAX ? WARM_PREFIX_MAX : capacity + 64;
    g_warm_prefix.entries = (WarmPrefixEntry*)calloc(capacity, sizeof(WarmPrefixEntry));
    if (!g_warm_prefix.entries)
        return;
    int path_chars = _snwprintf(g_warm_prefix.path, MAX_PATH, L"%swarm-prefixes.v1.idx", folder);
    if (path_chars < 0 || path_chars >= MAX_PATH) {
        pipeline_store_warm_prefix_end();
        return;
    }
    usize chars = wcslen(folder);
    if (chars && folder[chars - 1] == L'\\')
        folder[chars - 1] = 0;
    // Do not share directory deletion/rename: the snapshot and path must refer to the same folder.
    g_warm_prefix.watch = CreateFileW(folder, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                     OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
    g_warm_prefix.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_warm_prefix.ov.hEvent = g_warm_prefix.event;
    if (g_warm_prefix.watch != INVALID_HANDLE_VALUE && g_warm_prefix.event) {
        g_warm_prefix.watched = ReadDirectoryChangesW(g_warm_prefix.watch, g_warm_prefix.notifications,
            sizeof(g_warm_prefix.notifications), FALSE, FILE_NOTIFY_CHANGE_FILE_NAME |
            FILE_NOTIFY_CHANGE_ATTRIBUTES | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE |
            FILE_NOTIFY_CHANGE_CREATION, nullptr, &g_warm_prefix.ov, nullptr) != 0;
    }
    if (!warm_prefix_unchanged() || !warm_prefix_scan(capacity) || !warm_prefix_unchanged()) {
        pipeline_store_warm_prefix_end();
        return;
    }
    warm_prefix_load();
}

bool pipeline_store_warm_read_digest(u64 key, u64 out_parts[PIPELINE_DIGEST_PARTS]) {
    if (!key || !out_parts || !warm_prefix_unchanged())
        return pipeline_store_read_digest(key, out_parts);
    if (!pipeline_store_has(key))
        return false;
    AcquireSRWLockShared(&g_warm_prefix.lock);
    WarmPrefixEntry* e = warm_prefix_find(key);
    bool hit = e && e->verified;
    if (hit)
        memcpy(out_parts, e->record.parts, sizeof(e->record.parts));
    ReleaseSRWLockShared(&g_warm_prefix.lock);
    if (hit && warm_prefix_unchanged()) {
#ifdef SLUDGE_PIPELINE_STORE_TEST
        InterlockedIncrement(&g_warm_prefix.hits);
#endif
        return true;
    }
    if (!e || !warm_prefix_unchanged())
        return pipeline_store_read_digest(key, out_parts);
    WarmPrefixStamp stamp = {};
    bool ok = read_digest_prefix(key, out_parts, &stamp);
    if (ok && warm_prefix_unchanged() && warm_prefix_stamp_matches(stamp, e->record.stamp)) {
        AcquireSRWLockExclusive(&g_warm_prefix.lock);
        memcpy(e->record.parts, out_parts, sizeof(e->record.parts));
        e->record.check = warm_prefix_checksum(e->record, g_warm_prefix.driver);
        e->verified = true;
        g_warm_prefix.dirty = true;
        ReleaseSRWLockExclusive(&g_warm_prefix.lock);
    }
    return ok;
}

bool pipeline_store_warm_has_digest(const PipelineDigest& digest) {
    u64 key = digest_find(digest.parts);
    if (!key)
        return false;
    u64 parts[PIPELINE_DIGEST_PARTS];
    return pipeline_store_warm_read_digest(key, parts) && memcmp(parts, digest.parts, sizeof(parts)) == 0;
}

#ifdef SLUDGE_PIPELINE_STORE_TEST
bool pipeline_store_warm_prefix_test_active() { return warm_prefix_unchanged(); }
u32 pipeline_store_warm_prefix_test_hits() { return (u32)g_warm_prefix.hits; }
bool pipeline_store_warm_prefix_test_changed(u32 timeout_ms) {
    return g_warm_prefix.watched && WaitForSingleObject(g_warm_prefix.event, timeout_ms) == WAIT_OBJECT_0;
}
#endif

void pipeline_store_note(u64 key) {
    if (!key)
        return;
    wchar_t path[MAX_PATH];
    AcquireSRWLockShared(&g_store.lock);
    bool check = g_store.open && !keys_has(key);
    if (check)
        blob_path(path, key, L".pso");
    ReleaseSRWLockShared(&g_store.lock);
    if (!check)
        return;
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &a) ||
        (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        return;
    u64 size = ((u64)a.nFileSizeHigh << 32) | a.nFileSizeLow;
    AcquireSRWLockExclusive(&g_store.lock);
    if (g_store.open && !keys_has(key)) {
        keys_add(key);
        g_store.bytes += size;
    }
    ReleaseSRWLockExclusive(&g_store.lock);
}

void pipeline_store_usage(u32* count, u64* bytes) {
    AcquireSRWLockShared(&g_store.lock);
    *count = g_store.key_count;
    *bytes = g_store.bytes;
    ReleaseSRWLockShared(&g_store.lock);
}

// Read the file kept for `key` (malloc'ed; nullptr if none or damaged, which is then deleted).
// `cached` borrows the blob from the file so even a large blob needs no copy or second allocation.
static u8* load(u64 key, D3D12_CACHED_PIPELINE_STATE* cached, u64* parts, bool* has_parts) {
    wchar_t path[MAX_PATH];
    blob_path(path, key, L".pso");
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return nullptr;
    LARGE_INTEGER file_size;
    u8* file = nullptr;
    DWORD read = 0;
    bool whole =
        GetFileSizeEx(f, &file_size) && file_size.QuadPart > (LONGLONG)sizeof(StoreHeader) &&
        file_size.QuadPart <= STORE_MAX_FILE && (file = (u8*)malloc((usize)file_size.QuadPart)) != nullptr &&
        ReadFile(f, file, (DWORD)file_size.QuadPart, &read, nullptr) && read == (DWORD)file_size.QuadPart;
    CloseHandle(f);
    StoreHeader h = {};
    if (whole)
        memcpy(&h, file, sizeof(h));
    usize parts_size = (h.part_count == PIPELINE_DIGEST_PARTS ? PIPELINE_DIGEST_PARTS : 0) * sizeof(u64);
    usize rest = whole ? (usize)file_size.QuadPart - sizeof(h) : 0;
    u32 blob = rest >= parts_size ? (u32)(rest - parts_size) : 0;
    if (!whole || h.magic != STORE_MAGIC || h.format != STORE_FORMAT || h.driver != g_store.driver ||
        h.key != key || h.blob_size != blob || (h.part_count && !parts_size) || !blob ||
        h.checksum != pipeline_digest_hash(file + sizeof(h), rest)) {
        free(file);
        if (whole) {
            DeleteFileW(path);
            AcquireSRWLockExclusive(&g_store.lock);
            keys_remove(key);
            ReleaseSRWLockExclusive(&g_store.lock);
        }
        return nullptr;
    }
    *has_parts = parts_size != 0;
    if (parts_size)
        memcpy(parts, file + sizeof(h), parts_size);
    *cached = {file + sizeof(h) + parts_size, blob};
    return file;
}

static void cancel_writes(u64 key);
static void drop_file(u64 key) {
    wchar_t path[MAX_PATH];
    blob_path(path, key, L".pso");
    WIN32_FILE_ATTRIBUTE_DATA a;
    u64 size = GetFileAttributesExW(path, GetFileExInfoStandard, &a)
                   ? ((u64)a.nFileSizeHigh << 32) | a.nFileSizeLow
                   : 0;
    bool deleted = DeleteFileW(path) != 0;
    AcquireSRWLockExclusive(&g_store.lock);
    keys_remove(key);
    digest_remove_key_locked(key);
    if (deleted && g_store.bytes >= size)
        g_store.bytes -= size;
    ReleaseSRWLockExclusive(&g_store.lock);
}

static void drop(u64 key) {
    cancel_writes(key);
    drop_file(key);
}

void pipeline_store_drop(u64 key) {
    if (key && g_store.open)
        drop(key);
}

bool pipeline_store_drop_if_small(u64 key, u32 max_bytes) {
    if (!key)
        return false;
    wchar_t path[MAX_PATH];
    AcquireSRWLockShared(&g_store.lock);
    bool open = g_store.open;
    if (open)
        blob_path(path, key, L".pso");
    ReleaseSRWLockShared(&g_store.lock);
    if (!open)
        return false;
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &a) ||
        (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        return false;
    u64 size = ((u64)a.nFileSizeHigh << 32) | a.nFileSizeLow;
    if (size > max_bytes)
        return false;
    drop(key);
    return true;
}

static void keep(u64 key, const PipelineDigest& digest, ID3D12PipelineState* pso) {
    ID3DBlob* blob = nullptr;
    if (FAILED(pso->GetCachedBlob(&blob)) || !blob)
        return;
    usize blob_size = blob->GetBufferSize();
    if (!blob_size || blob_size > STORE_MAX_FILE - sizeof(StorePrefix)) {
        blob->Release();
        return;
    }
    u64 checksum = pipeline_digest_bytes(blob->GetBufferPointer(), blob_size,
                                         pipeline_digest_hash(digest.parts, sizeof(digest.parts)));
    StorePrefix prefix = {{STORE_MAGIC, STORE_FORMAT, g_store.driver, key,
                           (u32)blob_size, PIPELINE_DIGEST_PARTS, checksum}};
    memcpy(prefix.parts, digest.parts, sizeof(prefix.parts));
    // Written whole under a name of this thread's, then renamed: readers (other processes too) see the
    // old file or the new one, never a part.
    wchar_t temp[MAX_PATH], path[MAX_PATH], suffix[40];
    _snwprintf(suffix, ARRAY_COUNT(suffix), L".%lu.%lu.tmp", GetCurrentProcessId(), GetCurrentThreadId());
    blob_path(temp, key, suffix);
    blob_path(path, key, L".pso");
    bool ok = false;
    HANDLE f = CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD written = 0, more = 0;
        ok = WriteFile(f, &prefix, sizeof(prefix), &written, nullptr) && written == sizeof(prefix) &&
             WriteFile(f, blob->GetBufferPointer(), (DWORD)blob_size, &more, nullptr) && more == blob_size;
        CloseHandle(f);
        ok = ok && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING);
        if (!ok)
            DeleteFileW(temp);
    }
    blob->Release();
    if (!ok) {
        LOG_W_ONCE("gpu",
                   "pipeline store: cannot write a pipeline (error %lu); it is compiled again next run",
                   GetLastError());
        return;
    }
    AcquireSRWLockExclusive(&g_store.lock);
    if (!keys_has(key))
        g_store.bytes += sizeof(prefix) + blob_size;
    keys_add(key);
    bool new_description = digest_add_locked(digest.parts, key);
    ReleaseSRWLockExclusive(&g_store.lock);
    if (new_description)
        append_index(key, digest.parts);
}

// The head stays charged until the write and Release both finish. No driver
// blobs are queued: only this thread calls GetCachedBlob for runtime writes.
struct PendingWrite {
    u64 key;
    PipelineDigest digest;
    ID3D12PipelineState* pso;
    bool cancelled;
};
static struct {
    SRWLOCK lock;
    CONDITION_VARIABLE ready;
    HANDLE thread;
    PendingWrite entries[128];
    u32 head, count, limit;
    bool stopping;
    u32 skipped;
} g_writer;

#ifdef SLUDGE_PIPELINE_STORE_TEST
static HANDLE s_entered, s_resume;
void pipeline_store_test_gate(HANDLE entered, HANDLE resume) {
    s_entered = entered;
    s_resume = resume;
}
#endif

static void cancel_writes(u64 key) {
    auto& w = g_writer;
    AcquireSRWLockExclusive(&w.lock);
    for (u32 i = 0; i < w.count; i++) {
        PendingWrite& item = w.entries[(w.head + i) % w.limit];
        if (item.key == key)
            item.cancelled = true;
    }
    ReleaseSRWLockExclusive(&w.lock);
}

static DWORD WINAPI store_writer(void*) {
    auto& w = g_writer;
    for (;;) {
        AcquireSRWLockExclusive(&w.lock);
        while (!w.count && !w.stopping)
            SleepConditionVariableSRW(&w.ready, &w.lock, INFINITE, 0);
        if (!w.count) {
            ReleaseSRWLockExclusive(&w.lock);
            return 0;
        }
        PendingWrite& item = w.entries[w.head];
        bool write = !item.cancelled;
        ReleaseSRWLockExclusive(&w.lock);
#ifdef SLUDGE_PIPELINE_STORE_TEST
        if (s_entered) {
            SetEvent(s_entered);
            if (WaitForSingleObject(s_resume, 30000) != WAIT_OBJECT_0)
                abort();
        }
#endif
        if (write)
            keep(item.key, item.digest, item.pso);
        item.pso->Release();
        AcquireSRWLockExclusive(&w.lock);
        u64 undo = write && item.cancelled ? item.key : 0;
        w.head = (w.head + 1) % w.limit;
        w.count--;
        ReleaseSRWLockExclusive(&w.lock);
        // A drop raced the rename. Only this writer can install a later
        // runtime entry, so undo the cancelled write before moving on.
        if (undo)
            drop_file(undo);
    }
}

void pipeline_store_start_writer(u32 background) {
    auto& w = g_writer;
    if (!g_store.open || w.limit)
        return;
    w.limit = background < ARRAY_COUNT(w.entries) ? background : ARRAY_COUNT(w.entries);
    if (!w.limit)
        w.limit = 1;
    w.thread = CreateThread(nullptr, 0, store_writer, nullptr, 0, nullptr);
    if (!w.thread)
        LOG_W("gpu", "pipeline cache writer unavailable (%lu); runtime cache is read-only", GetLastError());
    else {
        SetThreadPriority(w.thread, THREAD_PRIORITY_BELOW_NORMAL);
        SetThreadDescription(w.thread, L"sludgemu pipeline cache writer");
    }
}

static void drain_writer() {
    auto& w = g_writer;
    if (w.thread) {
        AcquireSRWLockExclusive(&w.lock);
        w.stopping = true;
        ReleaseSRWLockExclusive(&w.lock);
        WakeConditionVariable(&w.ready);
        if (WaitForSingleObject(w.thread, INFINITE) != WAIT_OBJECT_0)
            FATAL("pipeline cache writer could not be joined");
        CloseHandle(w.thread);
        w.thread = nullptr;
    }
    w.stopping = false;
    w.limit = w.head = w.skipped = 0;
}

// Persistence is optional; compiling and returning the PSO is not. Backlog
// cannot spill into a synchronous write or an unbounded allocation.
static void persist(u64 key, const PipelineDigest& digest, ID3D12PipelineState* pso) {
    auto& w = g_writer;
    if (!w.limit) {
        keep(key, digest, pso); // offline helper; its caller consumes the file
        return;
    }
    if (!w.thread)
        return;
    AcquireSRWLockExclusive(&w.lock);
    if (w.count == w.limit) {
        u32 n = ++w.skipped;
        ReleaseSRWLockExclusive(&w.lock);
        if (!(n & (n - 1)))
            LOG_W("gpu", "pipeline writer full: %u optional cache writes skipped", n);
        return;
    }
    pso->AddRef();
    PendingWrite& item = w.entries[(w.head + w.count) % w.limit];
    item.key = key;
    memcpy(item.digest.parts, digest.parts, sizeof(digest.parts));
    item.pso = pso;
    item.cancelled = false;
    w.count++;
    ReleaseSRWLockExclusive(&w.lock);
    WakeConditionVariable(&w.ready);
}

PipelineStoreWrite::~PipelineStoreWrite() {
    if (!pso)
        return;
    if (key)
        persist(key, digest, pso);
    pso->Release();
}

// Names the parts of a kept description that differ from `now` (a few times).
static void report_other_description(u64 key, const u64* kept, const PipelineDigest& now) {
    if (InterlockedIncrement(&g_store.other_descriptions) > 8)
        return;
    char names[160];
    usize at = 0;
    names[0] = 0;
    for (u32 i = 0; i < PIPELINE_DIGEST_PARTS && at < sizeof(names); i++) {
        if (kept[i] == now.parts[i])
            continue;
        int n =
            snprintf(names + at, sizeof(names) - at, "%s%s", at ? ", " : "", now.names ? now.names[i] : "?");
        at += n > 0 ? (usize)n : 0;
    }
    LOG_W("gpu",
          "pipeline store: kept pipeline %016llx was made from another description (%s differ); it is "
          "compiled again",
          (unsigned long long)key, names);
}

static u32 live_room() {
#ifdef SLUDGE_PIPELINE_STORE_TEST
    // Exercise live publication independently of other processes on the test host.
    return pipeline_retention_slots(GiB(1), GiB(8), GiB(4));
#else
    MEMORYSTATUSEX m = {sizeof(m)};
    if (!GlobalMemoryStatusEx(&m))
        return 0;
    return pipeline_retention_slots(shader_schedule_for(0, m.ullTotalPhys).compile_budget,
                                    m.ullAvailPageFile, m.ullAvailPhys);
#endif
}

struct LivePso {
    u64 key;
    u64 parts[PIPELINE_DIGEST_PARTS];
    ID3D12PipelineState* pso;
    u32 driver_ms;
    volatile LONG pending;
};
static SRWLOCK g_live_lock = SRWLOCK_INIT;
static u32 g_live_capacity;
static LivePso* g_live;
static u32 g_live_count, g_live_cursor;
static bool g_live_runtime;
static u32 g_live_bound;

void pipeline_store_bound_live(u32 slots) {
    AcquireSRWLockExclusive(&g_live_lock);
    g_live_bound = slots;
    ReleaseSRWLockExclusive(&g_live_lock);
}

// A full set of unconsumed requests is backpressure, not a reason to run the
// driver and discard its result. Only a demand hit or a trim opens a slot.
bool pipeline_live_has_room() {
    u32 room = live_room();
    if (!room)
        return false;
    AcquireSRWLockShared(&g_live_lock);
    if (g_live_bound && room > g_live_bound)
        room = g_live_bound;
    bool fits = g_live_count < room;
    if (g_live_count == room) {
        for (u32 i = 0; i < g_live_count; i++) {
            if (!g_live[i].pending) {
                fits = true;
                break;
            }
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
    return fits;
}

// The caller takes its own reference before an eviction can release the cache's.
static ID3D12PipelineState* live_pso_find_locked(const u64* parts, bool prefetch) {
    for (u32 i = 0; i != g_live_count; i++) {
        LivePso& e = g_live[i];
        if (!memcmp(e.parts, parts, sizeof(e.parts))) {
            if (!prefetch && e.pending)
                InterlockedExchange(&e.pending, 0);
            e.pso->AddRef();
            return e.pso;
        }
    }
    return nullptr;
}

bool pipeline_store_live_candidate(u64 key) {
    AcquireSRWLockShared(&g_live_lock);
    bool found = false;
    for (u32 i = 0; i < g_live_count; i++) {
        if (g_live[i].key == key) {
            found = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
    return found;
}

ID3D12PipelineState* pipeline_store_live(const PipelineDigest& digest) {
    AcquireSRWLockShared(&g_live_lock);
    ID3D12PipelineState* live = live_pso_find_locked(digest.parts, false);
    ReleaseSRWLockShared(&g_live_lock);
    return live;
}

// Keep unconsumed preparations first, then costly creations. Rotate ties. Do not query
// COM reference counts: an external owner's last release needn't coincide with a cache miss.
static u32 live_victim() {
    u32 best = g_live_cursor % g_live_count;
    for (u32 n = 1; n < g_live_count; n++) {
        if (!g_live[best].pending && g_live[best].driver_ms < PIPELINE_SLOW_MS)
            break;
        u32 i = (g_live_cursor + n) % g_live_count;
        if (g_live[i].pending < g_live[best].pending ||
            (g_live[i].pending == g_live[best].pending && g_live[i].driver_ms < g_live[best].driver_ms))
            best = i;
    }
    g_live_cursor = best + 1;
    return best;
}

// Title streaming can use the remaining physical headroom after the last pipeline request.
// Shed surplus references on the existing shader sweep, never a mass driver release on a draw.
void pipeline_store_trim_live() {
    u32 room = live_room();
    u32 released = 0;
    for (;;) {
        AcquireSRWLockExclusive(&g_live_lock);
        if (g_live_count <= room) {
            ReleaseSRWLockExclusive(&g_live_lock);
            break;
        }
        u32 slot = live_victim();
        ID3D12PipelineState* retired = g_live[slot].pso;
        g_live[slot] = g_live[--g_live_count];
        ReleaseSRWLockExclusive(&g_live_lock);
        retired->Release();
        released++;
    }
    if (released)
        LOG_I("gpu", "pipeline retention: released %u cache references under memory pressure", released);
}

static bool live_pso_insert_locked(u64 key, const u64* parts, ID3D12PipelineState* pso, bool prefetch,
                                   u32 ms, u32 room, ID3D12PipelineState** retired) {
    // Helpers do not run the writer or replay. They need single-flight publication, not a
    // growing set of objects that cannot be used by the title's device.
    g_live_runtime |= prefetch || g_writer.limit != 0;
    u32 limit = g_live_runtime ? room : 1;
    if (g_live_bound && limit > g_live_bound)
        limit = g_live_bound;
    if (!limit)
        return false;
    if (g_live_count == g_live_capacity && g_live_count < limit) {
        u32 capacity = g_live_capacity ? 2 * g_live_capacity : 1;
        if (capacity > limit)
            capacity = limit;
        LivePso* entries = (LivePso*)realloc(g_live, capacity * sizeof(LivePso));
        if (!entries)
            return false;
        g_live = entries;
        g_live_capacity = capacity;
    }
    u32 slot = g_live_count;
    if (slot >= limit) {
        slot = live_victim();
        const LivePso& victim = g_live[slot];
        if (g_live_runtime && ((victim.pending && !prefetch) ||
            (victim.pending == prefetch && victim.driver_ms >= PIPELINE_SLOW_MS && victim.driver_ms > ms)))
            return false;
        *retired = victim.pso;
    } else {
        g_live_count++;
    }
    g_live[slot].key = key;
    memcpy(g_live[slot].parts, parts, sizeof(g_live[slot].parts));
    pso->AddRef();
    g_live[slot].pso = pso;
    g_live[slot].driver_ms = ms;
    g_live[slot].pending = prefetch;
    return true;
}

// A desktop description being created right now. Distinct console keys can reach the same description on
// different threads: the first to miss the live cache claims it (pipeline_build_begin) and the others wait
// for its result instead of compiling it again. Claims are linked under g_live_lock, which is never held
// across disk or driver calls. A failed creator leaves the next caller free to retry.
//
// A waiter is never slower than compiling the description itself: the owner started first, and a waiter
// on a thread of higher priority (a queue's front compiles on a thread-pool thread, the workers run below
// normal) lends the owner its priority until the owner is done, so the title's threads can't starve it.
struct PipelineWaiter {
    PipelineWaiter* next;
    ID3D12PipelineState* result;
    bool done;
};

struct PipelineBuild {
    const u64* parts; // the description; null when this make claimed none
    PipelineBuild* next;
    DWORD thread;     // the owner's
    int priority;     // the owner's thread priority when it claimed
    int lent;         // the highest priority a waiter lent it (== priority: none)
    PipelineWaiter* waiters;
};

static PipelineBuild* g_builds;
static CONDITION_VARIABLE g_build_done = CONDITION_VARIABLE_INIT;

// Raises the owner's thread to the caller's priority when that is higher. g_live_lock held exclusively,
// so the owner, which restores its priority only after unlinking under the lock, can't miss the change.
static void pipeline_build_lend_priority(PipelineBuild* owner) {
    int mine = GetThreadPriority(GetCurrentThread());
    if (mine == THREAD_PRIORITY_ERROR_RETURN || mine <= owner->lent)
        return;
    HANDLE thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, owner->thread);
    if (thread && SetThreadPriority(thread, mine))
        owner->lent = mine;
    else
        LOG_W_ONCE("gpu", "cannot raise the thread building a pipeline others wait for (%lu)", GetLastError());
    if (thread)
        CloseHandle(thread);
}

// The live pipeline for `parts` (a reference), or nullptr with the description claimed for this caller
// when `cacheable` (key != 0). Waits while another thread creates the same description. Every call is
// paired with pipeline_build_end.
static ID3D12PipelineState* pipeline_build_begin(PipelineBuild* b, const u64* parts, bool cacheable,
                                                bool prefetch = false) {
    memset(b, 0, sizeof(*b));
    // Lookups take the lock shared, like before claims existed: only a miss pays for the exclusive lock.
    AcquireSRWLockShared(&g_live_lock);
    ID3D12PipelineState* live = live_pso_find_locked(parts, prefetch);
    ReleaseSRWLockShared(&g_live_lock);
    if (live || !cacheable)
        return live;
    AcquireSRWLockExclusive(&g_live_lock);
    while (!(live = live_pso_find_locked(parts, prefetch))) {
        PipelineBuild* owner = g_builds;
        while (owner && memcmp(owner->parts, parts, sizeof(PipelineDigest::parts)) != 0)
            owner = owner->next;
        if (!owner) {
            b->parts = parts;
            b->next = g_builds;
            b->thread = GetCurrentThreadId();
            b->priority = GetThreadPriority(GetCurrentThread());
            b->lent = b->priority;
            g_builds = b;
            break;
        }
        if (prefetch)
            break; // An existing owner is already preparing it. Never join as a speculative waiter.
        PipelineWaiter waiter = {owner->waiters};
        owner->waiters = &waiter;
        pipeline_build_lend_priority(owner);
        while (!waiter.done)
            SleepConditionVariableSRW(&g_build_done, &g_live_lock, INFINITE, 0);
        if (waiter.result) {
            live = waiter.result;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_live_lock);
    return live;
}

// Ends the claim of pipeline_build_begin, if it made one: publishes `result` (nullptr: the make failed)
// before waking the waiters, and gives back any priority they lent.
static bool pipeline_build_end(PipelineBuild* b, u64 key, ID3D12PipelineState* result, bool prefetch, u32 ms) {
    if (!b->parts)
        return false;
    u32 room = result ? live_room() : 0;
    AcquireSRWLockExclusive(&g_live_lock);
    PipelineBuild** link = &g_builds;
    while (*link != b)
        link = &(*link)->next;
    *link = b->next;
    // Transfer a reference to each waiting caller before publishing. Eviction or zero
    // retention headroom cannot make a waiter recompile a successful result.
    bool wake = b->waiters != nullptr;
    for (PipelineWaiter* w = b->waiters; w; w = w->next) {
        if (result)
            result->AddRef();
        w->result = result;
        w->done = true;
    }
    ID3D12PipelineState* retired = nullptr;
    bool kept = result && live_pso_insert_locked(key, b->parts, result, prefetch && !wake, ms, room, &retired);
    bool lent = b->lent != b->priority;
    ReleaseSRWLockExclusive(&g_live_lock);
    if (lent && !SetThreadPriority(GetCurrentThread(), b->priority))
        LOG_W_ONCE("gpu", "cannot restore the priority of a thread that built a pipeline (%lu)", GetLastError());
    if (wake)
        WakeAllConditionVariable(&g_build_done);
    if (retired)
        retired->Release();
    return result && (kept || wake);
}

static void live_pso_reset() {
    AcquireSRWLockExclusive(&g_live_lock);
    for (u32 i = 0; i != g_live_count; i++)
        g_live[i].pso->Release();
    free(g_live);
    g_live = nullptr;
    g_live_capacity = 0;
    g_live_count = 0;
    g_live_cursor = 0;
    g_live_runtime = false;
    g_live_bound = 0;
    ReleaseSRWLockExclusive(&g_live_lock);
}

// A pipeline the live cache doesn't hold: from the store (its own key's blob, or another key's of the same
// description), else compiled and kept.
static HRESULT make_uncached(u64 key, const PipelineDigest& digest,
                             HRESULT (*create)(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                               ID3D12PipelineState** out),
                             void* context, ID3D12PipelineState** out, PipelineOrigin* origin,
                             PipelineStoreWrite* write, u32* creation_ms) {
    *out = nullptr;
    *origin = PIPELINE_COMPILED;
    // Separate actual creation from DXIL reload, blob I/O, digest checks and live-object hits.
    // Key by the requested variant even when another identity supplied the cached description.
    auto make = [&](const D3D12_CACHED_PIPELINE_STATE& cached, ProfStat stat) {
        u64 start = prof_now_qpc();
        HRESULT hr = create(context, cached, out);
        u64 us = prof_qpc_to_us(prof_now_qpc() - start);
        *creation_ms = (u32)(us / 1000);
        if (write && SUCCEEDED(hr) && cached.CachedBlobSizeInBytes)
            write->cached_ms = *creation_ms;
        if (prof_enabled())
            prof_record(stat, us, key, "pso");
        if (us >= 2000000)
            LOG_I("gpu", "driver %s pipeline %016llx took %llu ms", cached.CachedBlobSizeInBytes ? "cached" : "cold",
                  (unsigned long long)key, (unsigned long long)(us / 1000));
        return hr;
    };
    bool use = key && pipeline_store_has(key);
    if (use) {
        D3D12_CACHED_PIPELINE_STATE cached;
        u64 parts[PIPELINE_DIGEST_PARTS];
        bool has_parts = false;
        u8* file = load(key, &cached, parts, &has_parts);
        if (file && has_parts && memcmp(parts, digest.parts, sizeof(parts)) != 0) {
            // Not the driver's to refuse: kept anew below, for this description.
            report_other_description(key, parts, digest);
            free(file);
            file = nullptr;
            *origin = PIPELINE_REFUSED;
        }
        if (file) {
            HRESULT hr = make(cached, PROF_PSO_DRIVER_BLOB);
            free(file);
            if (SUCCEEDED(hr)) {
                *origin = PIPELINE_FROM_STORE;
                return hr;
            }
            // Out of memory or a lost/reset device says nothing about the blob: never delete valid cached
            // pipelines or try to recompile on a dead device.
            if (hr == E_OUTOFMEMORY || hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_HUNG ||
                hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR)
                return hr;
            // The driver changed in a way its fingerprint missed, or the description doesn't match what
            // the blob was made from: compiled again, and kept anew.
            drop(key);
            *origin = PIPELINE_REFUSED;
            // Named (a few): a key whose descriptions differ between processes is refused every run.
            if (InterlockedIncrement(&g_store.refused) <= 8)
                LOG_W("gpu",
                      "pipeline store: the driver refused kept pipeline %016llx (0x%08lx); it is compiled "
                      "again",
                      (unsigned long long)key, (unsigned long)hr);
        }
    }
    // Another key may already hold this exact description (the same desktop pipeline reached from a
    // different console identity, whose translation inputs differ only invisibly): reuse its blob
    // rather than compiling the same pipeline again. The kept file stays the canonical copy.
    if (g_store.open) {
        u64 other = digest_find(digest.parts);
        if (other && other != key) {
            D3D12_CACHED_PIPELINE_STATE cached;
            u64 parts[PIPELINE_DIGEST_PARTS];
            bool has_parts = false;
            u8* file = load(other, &cached, parts, &has_parts);
            if (file && has_parts && memcmp(parts, digest.parts, sizeof(parts)) == 0) {
                HRESULT hr2 = make(cached, PROF_PSO_DRIVER_ALIAS);
                free(file);
                if (SUCCEEDED(hr2)) {
                    *origin = PIPELINE_FROM_STORE;
                    return hr2;
                }
                if (hr2 == E_OUTOFMEMORY || hr2 == DXGI_ERROR_DEVICE_REMOVED ||
                    hr2 == DXGI_ERROR_DEVICE_HUNG || hr2 == DXGI_ERROR_DEVICE_RESET ||
                    hr2 == DXGI_ERROR_DRIVER_INTERNAL_ERROR)
                    return hr2;
                if (hr2 == E_INVALIDARG)
                    drop(other);
                LOG_W_ONCE("gpu",
                           "pipeline store: kept pipeline %016llx refused for %016llx too; compiled again",
                           (unsigned long long)other, (unsigned long long)key);
            } else {
                free(file);
            }
        }
    }
    D3D12_CACHED_PIPELINE_STATE none = {};
    HRESULT hr = make(none, PROF_PSO_DRIVER_COLD);
    if (SUCCEEDED(hr) && key && g_store.open) {
        if (write) {
            (*out)->AddRef();
            write->pso = *out;
            write->key = key;
            memcpy(write->digest.parts, digest.parts, sizeof(digest.parts));
            write->digest.names = nullptr;
        } else {
            persist(key, digest, *out);
        }
    }
    return hr;
}

HRESULT pipeline_store_make(u64 key, const PipelineDigest& digest,
                            HRESULT (*create)(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                              ID3D12PipelineState** out),
                            void* context, ID3D12PipelineState** out, PipelineOrigin* origin,
                            PipelineStoreWrite* write) {
    PipelineBuild build;
    if (ID3D12PipelineState* live = pipeline_build_begin(&build, digest.parts, key != 0)) {
        *out = live;
        *origin = PIPELINE_FROM_STORE;
        return S_OK;
    }
    u32 ms = 0;
    HRESULT hr = make_uncached(key, digest, create, context, out, origin, write, &ms);
    pipeline_build_end(&build, key, SUCCEEDED(hr) ? *out : nullptr, false, ms);
    return hr;
}

ReplayResult pipeline_store_prefetch(u64 key, const PipelineDigest& digest,
                                     HRESULT (*create)(void*, const D3D12_CACHED_PIPELINE_STATE&, ID3D12PipelineState**),
                                     void* context, u32 driver_ms) {
    // An already live object needs no disk proof. Do not consume a pending replay on this path.
    AcquireSRWLockShared(&g_live_lock);
    ID3D12PipelineState* live = live_pso_find_locked(digest.parts, true);
    ReleaseSRWLockShared(&g_live_lock);
    if (live) {
        live->Release();
        return ReplayResult::Ready;
    }
    // Same exact-description alias lookup as demand. An index entry alone is not evidence:
    // revalidate the file, checksum and every digest part before calling the driver, without
    // making demand wait for a speculative build until it has a usable blob.
    D3D12_CACHED_PIPELINE_STATE cached;
    auto verified = [&](u64 candidate) -> u8* {
        u64 parts[PIPELINE_DIGEST_PARTS];
        bool has_parts = false;
        u8* file = load(candidate, &cached, parts, &has_parts);
        if (file && has_parts && !memcmp(parts, digest.parts, sizeof(parts)))
            return file;
        free(file);
        return nullptr;
    };
    u8* file = pipeline_store_has(key) ? verified(key) : nullptr;
    if (!file) {
        u64 other = digest_find(digest.parts);
        if (!other || other == key || !(file = verified(other)))
            return ReplayResult::Unavailable;
    }
    PipelineBuild build;
    ID3D12PipelineState* pso = pipeline_build_begin(&build, digest.parts, true, true);
    // An in-flight owner may still fail or lose retention headroom before publication.
    HRESULT hr = pso || build.parts ? S_OK : S_FALSE;
    if (build.parts) {
        u64 start = prof_now_qpc();
        hr = create(context, cached, &pso);
        u64 us = prof_qpc_to_us(prof_now_qpc() - start);
        u32 ms = (u32)(us / 1000);
        bool published = pipeline_build_end(&build, key, hr == S_OK ? pso : nullptr, true,
                                            ms > driver_ms ? ms : driver_ms);
        if (hr == S_OK && pso && !published)
            hr = S_FALSE; // pressure changed during creation; no cache or demand reference survived
        if (us >= 2000000)
            LOG_I("gpu", "pipeline replay %016llx took %llu ms (0x%08lx)", (unsigned long long)key,
                  (unsigned long long)(us / 1000), (unsigned long)hr);
        if (FAILED(hr) && hr != E_OUTOFMEMORY)
            LOG_W_ONCE("gpu", "pipeline prefetch refused (0x%08lx); demand will build normally", (unsigned long)hr);
    }
    free(file);
    if (pso)
        pso->Release();
    if (hr == E_OUTOFMEMORY)
        return ReplayResult::OutOfMemory;
    if (hr == S_FALSE)
        return ReplayResult::Deferred;
    return hr == S_OK && pso ? ReplayResult::Ready : ReplayResult::Unavailable;
}

struct ComputeMake {
    ID3D12Device* device;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
    bool cached_only;
};

static HRESULT call_create_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                   ID3D12PipelineState** out) {
    __try {
        return device->CreateComputePipelineState(desc, IID_PPV_ARGS(out));
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        *out = nullptr;
        return PIPELINE_E_DRIVER_CRASH;
    }
}

static HRESULT create_compute(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                              ID3D12PipelineState** out) {
    ComputeMake* m = (ComputeMake*)context;
    if (m->cached_only && !cached.CachedBlobSizeInBytes)
        return PIPELINE_E_CACHE_MISS;
    m->desc.CachedPSO = cached;
    ShaderCompileScope compiling(!cached.CachedBlobSizeInBytes);
    return call_create_compute(m->device, &m->desc, out);
}

// {6f3c2a51-8d04-4b7e-9c1a-5e2d7b40f913}: the private data a root signature's digest is kept as.
static const GUID k_signature_digest = {
    0x6f3c2a51, 0x8d04, 0x4b7e, {0x9c, 0x1a, 0x5e, 0x2d, 0x7b, 0x40, 0xf9, 0x13}};

void pipeline_note_signature(ID3D12RootSignature* signature, const void* serialized, usize size) {
    u64 digest = pipeline_digest_hash(serialized, size);
    signature->SetPrivateData(k_signature_digest, sizeof(digest), &digest);
}

u64 pipeline_digest_signature(ID3D12RootSignature* signature) {
    u64 digest = 0;
    UINT size = sizeof(digest);
    if (!signature || FAILED(signature->GetPrivateData(k_signature_digest, &size, &digest)) ||
        size != sizeof(digest))
        return 0;
    return digest;
}

static PipelineDigest compute_digest(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    static const char* const k_names[PIPELINE_DIGEST_PARTS] = {"compute shader", "", "", "", "", "",
                                                               "root signature"};
    PipelineDigest digest = {};
    digest.parts[0] = pipeline_digest_hash(desc.CS.pShaderBytecode, desc.CS.BytecodeLength);
    digest.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(desc.pRootSignature);
    digest.names = k_names;
    return digest;
}

ID3D12PipelineState* pipeline_store_live_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    return pipeline_store_live(compute_digest(desc));
}

ReplayResult pipeline_store_prefetch_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                             u64 key, u32 driver_ms) {
    ComputeMake m = {device, desc, true};
    return pipeline_store_prefetch(key, compute_digest(desc), [](void* context, const D3D12_CACHED_PIPELINE_STATE& blob,
                                                              ID3D12PipelineState** out) {
        if (!pipeline_compile_try_background(PIPELINE_COMPILE_RESERVE))
            return S_FALSE;
        HRESULT hr = create_compute(context, blob, out);
        pipeline_compile_end(PIPELINE_COMPILE_RESERVE);
        return hr;
    }, &m, driver_ms);
}
bool pipeline_store_has_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, u64 key) {
    PipelineDigest digest = compute_digest(desc);
    u64 kept[PIPELINE_DIGEST_PARTS];
    return (pipeline_store_read_digest(key, kept) && memcmp(kept, digest.parts, sizeof(kept)) == 0) ||
           pipeline_store_has_digest(digest);
}

HRESULT pipeline_store_make_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                    u64 key, ID3D12PipelineState** out, PipelineOrigin* origin,
                                    bool cached_only, PipelineStoreWrite* write) {
    PipelineDigest digest = compute_digest(desc);
    ComputeMake m = {device, desc, cached_only};
    return pipeline_store_make(key, digest, create_compute, &m, out, origin, write);
}
