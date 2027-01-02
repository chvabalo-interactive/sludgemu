#include "gpu/shader_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

#include "common/log.h"

// File layouts. Bump a format when its layout changes (the generation covers what goes into them).
#define PROGRAM_MAGIC  0x50434c53u // "SLCP"
#define PROGRAM_FORMAT 2u
#define RECORDS_MAGIC  0x52434c53u // "SLCR"
#define RECORDS_FORMAT 1u
#define RECORDS_FILE   L"pipelines.log"
#define FAILED_MAGIC   0x46434c53u // "SLCF"
#define FAILED_FORMAT  1u
#define FAILED_FILE    L"failed.log"
#define PACK_FILE      L"programs.pack"
#define PACK_INDEX_FILE L"programs.idx"
#define PACK_INDEX_MAGIC 0x49434c53u // "SLCI"
#define PACK_INDEX_FORMAT 1u

// Nothing translated comes near this; a larger file is damaged.
#define PROGRAM_MAX_FILE (64u << 20)

struct PackIndexHeader {
    u32 magic;
    u32 format;
    u64 generation;
};

struct PackIndexRecord {
    u64 key;
    u64 offset;
    u32 code_size;
    u32 payload_size;
    u64 check; // hash of first 24 bytes seeded with generation
};

static_assert(sizeof(PackIndexHeader) == 16, "pack index header layout");
static_assert(sizeof(PackIndexRecord) == 32, "pack index record layout");

struct ProgramHeader {
    u32 magic;
    u32 format;
    u64 generation;
    u64 key;
    u32 code_size;
    u32 payload_size;
    u64 checksum; // of the payload
};

struct RecordsHeader {
    u32 magic;
    u32 format;
    u64 generation;
};

struct StoredRecord {
    CacheRecord record;
    u64 check; // of the record, seeded with the generation
};

struct FailedRecord {
    u64 key;
    u32 code_size;
    u32 pad;
    u64 check; // of key+code_size, seeded with the generation
};

struct FailedSlot {
    u64 key;
    u32 code_size;
    u32 used;
};

struct PackSlot {
    u64 key;
    u64 offset;       // byte offset of ProgramHeader in programs.pack
    u32 code_size;
    u32 payload_size; // bytes following ProgramHeader
    u32 used;
    u32 pad;
};

static_assert(sizeof(ProgramHeader) == 40, "program file header layout");
static_assert(sizeof(StoredRecord) == 32, "record layout");
static_assert(sizeof(FailedRecord) == 24, "failed record layout");

static struct {
    bool open;
    u64 generation;
    wchar_t root[MAX_PATH];   // with a trailing backslash
    wchar_t folder[MAX_PATH]; // root + generation, with a trailing backslash
    HANDLE records;           // INVALID_HANDLE_VALUE when there is no log
    SRWLOCK records_lock;
    HANDLE failed_file;       // INVALID_HANDLE_VALUE when read-only or unavailable
    SRWLOCK failed_lock;
    FailedSlot* failed_slots;
    u32 failed_cap;           // power of two
    u32 failed_count;
    HANDLE pack_file;         // INVALID_HANDLE_VALUE when unavailable
    HANDLE pack_idx_file;     // persistent append-only sidecar index (programs.idx)
    HANDLE pack_read_file;    // overlapped read-only handle: concurrent indexed reads, no seek/lock
    u64 pack_write_pos;
    bool pack_writable;
    SRWLOCK pack_lock;
    PackSlot* pack_slots;
    u32 pack_cap;             // power of two
    u32 pack_count;
    volatile long pack_reads_in_flight; // overlapped pack reads holding a snapshot of pack_read_file
    HANDLE* io_events;                  // pooled manual-reset completion events (cache lifetime)
    u32 io_event_count;
    u32 io_event_capacity;
    SRWLOCK io_event_lock;
} g_cache = {false, 0, {}, {}, INVALID_HANDLE_VALUE, SRWLOCK_INIT, INVALID_HANDLE_VALUE, SRWLOCK_INIT,
             nullptr, 0, 0, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, INVALID_HANDLE_VALUE, 0, false,
             SRWLOCK_INIT, nullptr, 0, 0, 0, nullptr, 0, 0, SRWLOCK_INIT};

static u64 hash_bytes(const void* data, usize size, u64 h) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

#define HASH_BASIS 0xcbf29ce484222325ull

// --- opening -----------------------------------------------------------------------------------------

static bool make_directory(const wchar_t* path) {
    return CreateDirectoryW(path, nullptr) || GetLastError() == ERROR_ALREADY_EXISTS;
}

// Marks the folder as used now: pruning goes by its last write time, which files written into it
// update too, but a run that finds everything cached writes nothing.
static void touch(const wchar_t* folder) {
    HANDLE h =
        CreateFileW(folder, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    SetFileTime(h, nullptr, nullptr, &now);
    CloseHandle(h);
}

static u64 failed_check(u64 key, u32 code_size) {
    u64 data[2] = {key, code_size}; // no padding: its bytes would be whatever the stack held
    return hash_bytes(&data, sizeof(data), HASH_BASIS ^ g_cache.generation);
}

static bool failed_set_insert_locked(u64 key, u32 code_size) {
    if (g_cache.failed_count * 2 >= g_cache.failed_cap) {
        u32 new_cap = g_cache.failed_cap ? g_cache.failed_cap * 2 : 256;
        FailedSlot* next = (FailedSlot*)calloc(new_cap, sizeof(FailedSlot));
        if (!next)
            return false;
        u32 mask = new_cap - 1;
        for (u32 i = 0; i < g_cache.failed_cap; i++) {
            if (!g_cache.failed_slots[i].used)
                continue;
            u32 h = (u32)((g_cache.failed_slots[i].key ^ (g_cache.failed_slots[i].key >> 33)) *
                          0xff51afd7ed558ccdull) & mask;
            while (next[h].used)
                h = (h + 1) & mask;
            next[h] = g_cache.failed_slots[i];
        }
        free(g_cache.failed_slots);
        g_cache.failed_slots = next;
        g_cache.failed_cap = new_cap;
    }
    u32 mask = g_cache.failed_cap - 1;
    u32 h = (u32)((key ^ (key >> 33)) * 0xff51afd7ed558ccdull) & mask;
    while (g_cache.failed_slots[h].used) {
        if (g_cache.failed_slots[h].key == key && g_cache.failed_slots[h].code_size == code_size)
            return false; // already present
        h = (h + 1) & mask;
    }
    g_cache.failed_slots[h] = {key, code_size, 1};
    g_cache.failed_count++;
    return true;
}

static void failed_load_locked(HANDLE f) {
    LARGE_INTEGER start = {};
    SetFilePointerEx(f, start, nullptr, FILE_BEGIN);
    RecordsHeader h = {};
    DWORD read = 0;
    u64 valid_end = 0;
    if (ReadFile(f, &h, sizeof(h), &read, nullptr) && read == sizeof(h) && h.magic == FAILED_MAGIC &&
        h.format == FAILED_FORMAT && h.generation == g_cache.generation) {
        valid_end = sizeof(h);
        FailedRecord batch[256];
        bool more = true;
        while (more) {
            if (!ReadFile(f, batch, sizeof(batch), &read, nullptr) || read == 0)
                break;
            u32 n = read / sizeof(FailedRecord);
            more = read == sizeof(batch);
            for (u32 i = 0; i < n; i++) {
                if (batch[i].check != failed_check(batch[i].key, batch[i].code_size)) {
                    more = false;
                    break;
                }
                failed_set_insert_locked(batch[i].key, batch[i].code_size);
                valid_end += sizeof(FailedRecord);
            }
            if (n * sizeof(FailedRecord) != read)
                more = false;
        }
    }
    if (g_cache.failed_file != INVALID_HANDLE_VALUE) {
        bool ok = true;
        if (valid_end == 0) {
            RecordsHeader fresh = {FAILED_MAGIC, FAILED_FORMAT, g_cache.generation};
            LARGE_INTEGER z = {};
            DWORD written = 0;
            ok = SetFilePointerEx(f, z, nullptr, FILE_BEGIN) &&
                 WriteFile(f, &fresh, sizeof(fresh), &written, nullptr) && written == sizeof(fresh);
            valid_end = sizeof(fresh);
        }
        LARGE_INTEGER end;
        end.QuadPart = (LONGLONG)valid_end;
        ok = ok && SetFilePointerEx(f, end, nullptr, FILE_BEGIN) && SetEndOfFile(f);
        if (!ok) {
            CloseHandle(f);
            g_cache.failed_file = INVALID_HANDLE_VALUE;
        }
    }
}

// The payload: fixed fields, then the DXIL.
#define PAYLOAD_FIXED_BYTES                                                                                  \
    (7 * 4 + SHADER_MAX_VERTEX_ELEMENTS * 4 + SHADER_MAX_ROOT_PARAMETERS * 2 +                               \
     SHADER_MAX_INLINE_SAMPLERS * sizeof(InlineSampler))

static u32 pack_hash(u64 key, u32 code_size) {
    u64 h = key ^ ((u64)code_size * 0x9e3779b97f4a7c15ull);
    return (u32)((h ^ (h >> 33)) * 0xff51afd7ed558ccdull);
}

static bool pack_index_put_locked(u64 key, u32 code_size, u64 offset, u32 payload_size) {
    if (g_cache.pack_count * 2 >= g_cache.pack_cap) {
        u32 new_cap = g_cache.pack_cap ? g_cache.pack_cap * 2 : 1024;
        PackSlot* next = (PackSlot*)calloc(new_cap, sizeof(PackSlot));
        if (!next)
            return false;
        u32 mask = new_cap - 1;
        for (u32 i = 0; i < g_cache.pack_cap; i++) {
            if (!g_cache.pack_slots[i].used)
                continue;
            u32 h = pack_hash(g_cache.pack_slots[i].key, g_cache.pack_slots[i].code_size) & mask;
            while (next[h].used)
                h = (h + 1) & mask;
            next[h] = g_cache.pack_slots[i];
        }
        free(g_cache.pack_slots);
        g_cache.pack_slots = next;
        g_cache.pack_cap = new_cap;
    }
    u32 mask = g_cache.pack_cap - 1;
    u32 h = pack_hash(key, code_size) & mask;
    while (g_cache.pack_slots[h].used) {
        if (g_cache.pack_slots[h].key == key && g_cache.pack_slots[h].code_size == code_size) {
            g_cache.pack_slots[h].offset = offset;
            g_cache.pack_slots[h].payload_size = payload_size;
            return true;
        }
        h = (h + 1) & mask;
    }
    g_cache.pack_slots[h] = {key, offset, code_size, payload_size, 1, 0};
    g_cache.pack_count++;
    return true;
}

static bool pack_index_get_locked(u64 key, u32 code_size, u64* offset, u32* payload_size) {
    if (!g_cache.pack_cap)
        return false;
    u32 mask = g_cache.pack_cap - 1;
    u32 h = pack_hash(key, code_size) & mask;
    while (g_cache.pack_slots[h].used) {
        if (g_cache.pack_slots[h].key == key && g_cache.pack_slots[h].code_size == code_size) {
            if (offset)
                *offset = g_cache.pack_slots[h].offset;
            if (payload_size)
                *payload_size = g_cache.pack_slots[h].payload_size;
            return true;
        }
        h = (h + 1) & mask;
    }
    return false;
}

static u64 pack_idx_check(const PackIndexRecord& r) {
    return hash_bytes(&r, offsetof(PackIndexRecord, check), HASH_BASIS ^ g_cache.generation);
}

static bool pack_verify_anchor(HANDLE pack_f, const PackIndexRecord& rec) {
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG)rec.offset;
    ProgramHeader h = {};
    DWORD read = 0;
    return SetFilePointerEx(pack_f, at, nullptr, FILE_BEGIN) && ReadFile(pack_f, &h, sizeof(h), &read, nullptr) &&
           read == sizeof(h) && h.magic == PROGRAM_MAGIC && h.format == PROGRAM_FORMAT &&
           h.generation == g_cache.generation && h.key == rec.key && h.code_size == rec.code_size &&
           h.payload_size == rec.payload_size;
}

static void pack_index_clear_locked() {
    free(g_cache.pack_slots);
    g_cache.pack_slots = nullptr;
    g_cache.pack_cap = 0;
    g_cache.pack_count = 0;
}

static void pack_open_locked(bool writable) {
    wchar_t ppath[MAX_PATH], ipath[MAX_PATH];
    _snwprintf(ppath, MAX_PATH, L"%s%s", g_cache.folder, PACK_FILE);
    _snwprintf(ipath, MAX_PATH, L"%s%s", g_cache.folder, PACK_INDEX_FILE);
    HANDLE f = writable
                   ? CreateFileW(ppath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)
                   : CreateFileW(ppath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return;
    g_cache.pack_file = f;
    g_cache.pack_writable = writable;

    LARGE_INTEGER file_size = {};
    if (!GetFileSizeEx(f, &file_size) || file_size.QuadPart < 0)
        return;
    u64 total = (u64)file_size.QuadPart;
    u64 pos = 0;
    u64 idx_valid_end = 0;
    bool idx_valid_header = false;
    bool idx_dirty = false;
    u32 idx_count = 0;

    // 1. Fast path: load crash-safe sidecar index (programs.idx) sequentially in 64 KiB chunks.
    HANDLE idxf = writable
                      ? CreateFileW(ipath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_ALWAYS, FILE_FLAG_SEQUENTIAL_SCAN, nullptr)
                      : CreateFileW(ipath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (idxf != INVALID_HANDLE_VALUE && total > 0) {
        PackIndexHeader ih = {};
        DWORD read = 0;
        if (ReadFile(idxf, &ih, sizeof(ih), &read, nullptr) && read == sizeof(ih) &&
            ih.magic == PACK_INDEX_MAGIC && ih.format == PACK_INDEX_FORMAT &&
            ih.generation == g_cache.generation) {
            idx_valid_header = true;
            idx_valid_end = sizeof(ih);
            PackIndexRecord first_rec = {}, last_rec = {};
            PackIndexRecord batch[2048]; // 64 KiB sequential chunk
            bool more = true;
            while (more) {
                if (!ReadFile(idxf, batch, sizeof(batch), &read, nullptr) || read == 0)
                    break;
                u32 n = read / sizeof(PackIndexRecord);
                more = (read == sizeof(batch));
                for (u32 i = 0; i < n; i++) {
                    const PackIndexRecord& r = batch[i];
                    if (r.offset != pos || r.payload_size <= PAYLOAD_FIXED_BYTES ||
                        r.payload_size > PROGRAM_MAX_FILE - sizeof(ProgramHeader) ||
                        pos + sizeof(ProgramHeader) + r.payload_size > total ||
                        r.check != pack_idx_check(r)) {
                        more = false;
                        idx_dirty = true;
                        break;
                    }
                    if (idx_count == 0)
                        first_rec = r;
                    last_rec = r;
                    pack_index_put_locked(r.key, r.code_size, r.offset, r.payload_size);
                    pos += sizeof(ProgramHeader) + (u64)r.payload_size;
                    idx_valid_end += sizeof(PackIndexRecord);
                    idx_count++;
                }
                if (n * sizeof(PackIndexRecord) != read) {
                    more = false;
                    idx_dirty = true;
                }
            }
            // Anchor check: verify first and last indexed ProgramHeader match programs.pack.
            if (idx_count > 0 && (!pack_verify_anchor(f, first_rec) ||
                                  (idx_count > 1 && !pack_verify_anchor(f, last_rec)))) {
                pack_index_clear_locked();
                pos = 0;
                idx_count = 0;
                idx_valid_end = sizeof(PackIndexHeader);
                idx_dirty = true;
            }
        } else {
            idx_dirty = true;
        }
    } else if (idxf != INVALID_HANDLE_VALUE) {
        PackIndexHeader ih = {};
        DWORD read = 0;
        if (ReadFile(idxf, &ih, sizeof(ih), &read, nullptr) && read == sizeof(ih) &&
            ih.magic == PACK_INDEX_MAGIC && ih.format == PACK_INDEX_FORMAT &&
            ih.generation == g_cache.generation) {
            idx_valid_header = true;
            idx_valid_end = sizeof(ih);
            LARGE_INTEGER isz = {};
            if (GetFileSizeEx(idxf, &isz) && (u64)isz.QuadPart != sizeof(ih))
                idx_dirty = true;
        } else {
            idx_dirty = true;
        }
    }

    // 2. Incremental tail scan for any records appended past programs.idx (or full scan on upgrade).
    struct TailList {
        PackIndexRecord* data;
        u32 count, cap;
    } tail = {};
    bool tail_ok = true;
    while (pos + sizeof(ProgramHeader) <= total) {
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG)pos;
        ProgramHeader h = {};
        DWORD read = 0;
        if (!SetFilePointerEx(f, at, nullptr, FILE_BEGIN) || !ReadFile(f, &h, sizeof(h), &read, nullptr) ||
            read != sizeof(h))
            break;
        if (h.magic != PROGRAM_MAGIC || h.format != PROGRAM_FORMAT || h.generation != g_cache.generation ||
            h.payload_size <= PAYLOAD_FIXED_BYTES || h.payload_size > PROGRAM_MAX_FILE - sizeof(ProgramHeader) ||
            pos + sizeof(ProgramHeader) + h.payload_size > total)
            break;
        pack_index_put_locked(h.key, h.code_size, pos, h.payload_size);
        if (writable && idxf != INVALID_HANDLE_VALUE && tail_ok) {
            if (tail.count == tail.cap) {
                u32 new_cap = tail.cap ? tail.cap * 2 : 256;
                auto* grown = (PackIndexRecord*)realloc(tail.data, (usize)new_cap * sizeof(PackIndexRecord));
                if (grown) {
                    tail.data = grown;
                    tail.cap = new_cap;
                } else {
                    tail_ok = false;
                }
            }
            if (tail_ok && tail.count < tail.cap) {
                PackIndexRecord rec = {h.key, pos, h.code_size, h.payload_size, 0};
                rec.check = pack_idx_check(rec);
                tail.data[tail.count++] = rec;
            }
        }
        pos += sizeof(ProgramHeader) + (u64)h.payload_size;
    }

    if (writable && pos != total) {
        LARGE_INTEGER end;
        end.QuadPart = (LONGLONG)pos;
        SetFilePointerEx(f, end, nullptr, FILE_BEGIN);
        SetEndOfFile(f);
    }

    // 3. Synchronize writable programs.idx handle (truncate any torn tail and append missing records).
    if (writable && idxf != INVALID_HANDLE_VALUE) {
        bool ok = true;
        if (!idx_valid_header) {
            PackIndexHeader fresh = {PACK_INDEX_MAGIC, PACK_INDEX_FORMAT, g_cache.generation};
            LARGE_INTEGER z = {};
            DWORD wr = 0;
            ok = SetFilePointerEx(idxf, z, nullptr, FILE_BEGIN) &&
                 WriteFile(idxf, &fresh, sizeof(fresh), &wr, nullptr) && wr == sizeof(fresh);
            idx_valid_end = sizeof(fresh);
            idx_dirty = true;
        }
        if (ok && (idx_dirty || tail.count)) {
            LARGE_INTEGER end;
            end.QuadPart = (LONGLONG)idx_valid_end;
            ok = SetFilePointerEx(idxf, end, nullptr, FILE_BEGIN) && SetEndOfFile(idxf);
            if (ok && tail.count) {
                DWORD bytes = tail.count * sizeof(PackIndexRecord);
                DWORD wr = 0;
                ok = WriteFile(idxf, tail.data, bytes, &wr, nullptr) && wr == bytes;
            }
        }
        if (ok) {
            g_cache.pack_idx_file = idxf;
        } else {
            CloseHandle(idxf);
            g_cache.pack_idx_file = INVALID_HANDLE_VALUE;
        }
    } else if (idxf != INVALID_HANDLE_VALUE) {
        CloseHandle(idxf);
    }
    free(tail.data);

    g_cache.pack_write_pos = pos;
    g_cache.pack_read_file = CreateFileW(ppath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                         OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
}

// Manual-reset completion events pooled for the cache's lifetime (created on demand, all closed
// in pack_close_locked after the in-flight drain, when none can be checked out). No handle is
// retained per reader thread, so transient threads cannot leak events.
static HANDLE pack_event_checkout() {
    HANDLE ev = nullptr;
    AcquireSRWLockExclusive(&g_cache.io_event_lock);
    if (g_cache.io_event_count)
        ev = g_cache.io_events[--g_cache.io_event_count];
    ReleaseSRWLockExclusive(&g_cache.io_event_lock);
    if (!ev)
        ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return ev;
}

static void pack_event_checkin(HANDLE ev) {
    if (!ev)
        return;
    ResetEvent(ev);
    AcquireSRWLockExclusive(&g_cache.io_event_lock);
    if (g_cache.io_event_count == g_cache.io_event_capacity) {
        u32 capacity = g_cache.io_event_capacity ? g_cache.io_event_capacity * 2 : 16;
        HANDLE* grown = (HANDLE*)realloc(g_cache.io_events, capacity * sizeof(HANDLE));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_cache.io_event_lock);
            CloseHandle(ev);
            return;
        }
        g_cache.io_events = grown;
        g_cache.io_event_capacity = capacity;
    }
    g_cache.io_events[g_cache.io_event_count++] = ev;
    ReleaseSRWLockExclusive(&g_cache.io_event_lock);
}

static void pack_read_done() {
    if (InterlockedDecrement(&g_cache.pack_reads_in_flight) == 0)
        WakeByAddressAll((PVOID)&g_cache.pack_reads_in_flight); // a close drain may be waiting
}

static void pack_close_locked() {
    // The caller (shader_cache_close) holds pack_lock exclusively, so no new read snapshots can
    // start; in-flight overlapped reads decrement without the lock. Drain (without spinning on
    // slow I/O) before closing the handle so it stays live through every pending read (never a
    // reused HANDLE value), and before closing pooled events (checked-out events are returned
    // before the decrement).
    LONG in_flight;
    while ((in_flight = InterlockedCompareExchange(&g_cache.pack_reads_in_flight, 0, 0)) > 0)
        WaitOnAddress(&g_cache.pack_reads_in_flight, &in_flight, sizeof(in_flight), INFINITE);
    AcquireSRWLockExclusive(&g_cache.io_event_lock);
    for (u32 i = 0; i < g_cache.io_event_count; i++)
        CloseHandle(g_cache.io_events[i]);
    free(g_cache.io_events);
    g_cache.io_events = nullptr;
    g_cache.io_event_count = g_cache.io_event_capacity = 0;
    ReleaseSRWLockExclusive(&g_cache.io_event_lock);
    if (g_cache.pack_read_file != INVALID_HANDLE_VALUE)
        CloseHandle(g_cache.pack_read_file);
    g_cache.pack_read_file = INVALID_HANDLE_VALUE;
    if (g_cache.pack_idx_file != INVALID_HANDLE_VALUE)
        CloseHandle(g_cache.pack_idx_file);
    g_cache.pack_idx_file = INVALID_HANDLE_VALUE;
    if (g_cache.pack_file != INVALID_HANDLE_VALUE)
        CloseHandle(g_cache.pack_file);
    g_cache.pack_file = INVALID_HANDLE_VALUE;
    g_cache.pack_write_pos = 0;
    g_cache.pack_writable = false;
    free(g_cache.pack_slots);
    g_cache.pack_slots = nullptr;
    g_cache.pack_cap = 0;
    g_cache.pack_count = 0;
}

bool shader_cache_open(const wchar_t* root, u64 generation, bool records) {
    shader_cache_close();
    usize n = wcslen(root);
    // Room for the generation folder and a file name in it (key and temporary suffix).
    if (!n || n + 64 >= MAX_PATH)
        return false;
    const wchar_t* separator = root[n - 1] == L'\\' || root[n - 1] == L'/' ? L"" : L"\\";
    _snwprintf(g_cache.root, MAX_PATH, L"%s%s", root, separator);
    _snwprintf(g_cache.folder, MAX_PATH, L"%s%016llx\\", g_cache.root, (unsigned long long)generation);
    if (!make_directory(g_cache.root) || !make_directory(g_cache.folder)) {
        g_cache.root[0] = g_cache.folder[0] = 0;
        return false;
    }
    touch(g_cache.folder);
    g_cache.generation = generation;
    // One process at a time keeps the log (a second sludgemu running the title goes without).
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", g_cache.folder, RECORDS_FILE);
    if (records)
        g_cache.records = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                      OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    wchar_t fpath[MAX_PATH];
    _snwprintf(fpath, MAX_PATH, L"%s%s", g_cache.folder, FAILED_FILE);
    AcquireSRWLockExclusive(&g_cache.failed_lock);
    if (records) {
        g_cache.failed_file = CreateFileW(fpath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (g_cache.failed_file != INVALID_HANDLE_VALUE)
            failed_load_locked(g_cache.failed_file);
    } else {
        HANDLE rf = CreateFileW(fpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (rf != INVALID_HANDLE_VALUE) {
            failed_load_locked(rf);
            CloseHandle(rf);
        }
    }
    ReleaseSRWLockExclusive(&g_cache.failed_lock);
    AcquireSRWLockExclusive(&g_cache.pack_lock);
    pack_open_locked(records);
    ReleaseSRWLockExclusive(&g_cache.pack_lock);
    g_cache.open = true;
    return true;
}

void shader_cache_close() {
    shader_cache_warm_end(); // finish or discard a warm-only table before closing the pack
    if (g_cache.records != INVALID_HANDLE_VALUE)
        CloseHandle(g_cache.records);
    g_cache.records = INVALID_HANDLE_VALUE;
    AcquireSRWLockExclusive(&g_cache.failed_lock);
    if (g_cache.failed_file != INVALID_HANDLE_VALUE)
        CloseHandle(g_cache.failed_file);
    g_cache.failed_file = INVALID_HANDLE_VALUE;
    free(g_cache.failed_slots);
    g_cache.failed_slots = nullptr;
    g_cache.failed_cap = 0;
    g_cache.failed_count = 0;
    ReleaseSRWLockExclusive(&g_cache.failed_lock);
    AcquireSRWLockExclusive(&g_cache.pack_lock);
    pack_close_locked();
    ReleaseSRWLockExclusive(&g_cache.pack_lock);
    g_cache.open = false;
    g_cache.root[0] = g_cache.folder[0] = 0;
}

bool shader_cache_is_failed(u64 key, u32 code_size) {
    if (!g_cache.open)
        return false;
    AcquireSRWLockShared(&g_cache.failed_lock);
    bool found = false;
    if (g_cache.failed_cap) {
        u32 mask = g_cache.failed_cap - 1;
        u32 h = (u32)((key ^ (key >> 33)) * 0xff51afd7ed558ccdull) & mask;
        while (g_cache.failed_slots[h].used) {
            if (g_cache.failed_slots[h].key == key && g_cache.failed_slots[h].code_size == code_size) {
                found = true;
                break;
            }
            h = (h + 1) & mask;
        }
    }
    ReleaseSRWLockShared(&g_cache.failed_lock);
    return found;
}

void shader_cache_mark_failed(u64 key, u32 code_size) {
    if (!g_cache.open)
        return;
    AcquireSRWLockExclusive(&g_cache.failed_lock);
    bool added = failed_set_insert_locked(key, code_size);
    if (added && g_cache.failed_file != INVALID_HANDLE_VALUE) {
        FailedRecord rec = {key, code_size, 0, failed_check(key, code_size)};
        LARGE_INTEGER zero = {};
        DWORD written = 0;
        SetFilePointerEx(g_cache.failed_file, zero, nullptr, FILE_END);
        WriteFile(g_cache.failed_file, &rec, sizeof(rec), &written, nullptr);
    }
    ReleaseSRWLockExclusive(&g_cache.failed_lock);
}

const wchar_t* shader_cache_folder() {
    return g_cache.folder;
}

const wchar_t* shader_cache_root() {
    return g_cache.root;
}

u64 shader_cache_generation() {
    return g_cache.generation;
}

// --- programs ----------------------------------------------------------------------------------------

static void program_path(wchar_t* out, u64 key, const wchar_t* suffix) {
    _snwprintf(out, MAX_PATH, L"%s%016llx%s", g_cache.folder, (unsigned long long)key, suffix);
}

struct Cursor {
    u8* at;
    u8* end;
};

struct ReadCursor {
    const u8* at;
    const u8* end;
};

static void put(Cursor* c, const void* data, usize size) {
    memcpy(c->at, data, size);
    c->at += size;
}

static void put_u32(Cursor* c, u32 v) {
    put(c, &v, 4);
}

static bool take(ReadCursor* c, void* data, usize size) {
    if ((usize)(c->end - c->at) < size)
        return false;
    memcpy(data, c->at, size);
    c->at += size;
    return true;
}

// Dedicated private heap for shrinkable DXIL payloads and transient shader inputs, isolating them
// from long-lived CRT allocations so shrink sweeps can decommit freed segments cleanly.
static INIT_ONCE g_dxil_heap_once = INIT_ONCE_STATIC_INIT;
static HANDLE g_dxil_heap = nullptr;

static BOOL CALLBACK init_dxil_heap(PINIT_ONCE, PVOID, PVOID*) {
    g_dxil_heap = HeapCreate(0, 0, 0);
    return g_dxil_heap != nullptr;
}

// The heap handle, published by the InitOnce: every entry point reads it through here so no caller
// races the callback's write to g_dxil_heap (a stale null would leak the block instead of freeing it).
static HANDLE dxil_heap() {
    return InitOnceExecuteOnce(&g_dxil_heap_once, init_dxil_heap, nullptr, nullptr) ? g_dxil_heap : nullptr;
}

void* shader_binary_alloc(usize size) {
    HANDLE heap = dxil_heap();
    return heap ? HeapAlloc(heap, 0, size ? size : 1) : nullptr;
}

void shader_binary_free_owner(void* ptr) {
    if (ptr) {
        if (HANDLE heap = dxil_heap())
            HeapFree(heap, 0, ptr);
    }
}

void shader_binary_heap_compact() {
    if (HANDLE heap = dxil_heap())
        (void)HeapCompact(heap, 0);
}

void shader_binary_free(ShaderBinary* b) {
    shader_binary_free_owner(b->dxil_owner);
    b->dxil = nullptr;
    b->dxil_owner = nullptr;
    b->dxil_size = 0;
}

// Takes ownership of the read record buffer `file` in all outcomes: freed on any parse/checksum
// failure, transferred to `out` (dxil_owner = file, dxil = the payload inside it) on success. No
// second copy of the DXIL is made.
static bool decode_program_owned(u8* file, usize file_size, u64 key, u32 code_size, ShaderBinary* out) {
    if (file_size <= sizeof(ProgramHeader)) {
        shader_binary_free_owner(file);
        return false;
    }
    ProgramHeader h;
    memcpy(&h, file, sizeof(h));
    usize payload = file_size - sizeof(h);
    bool valid = h.magic == PROGRAM_MAGIC && h.format == PROGRAM_FORMAT &&
                 h.generation == g_cache.generation && h.key == key && h.code_size == code_size &&
                 h.payload_size == payload && payload > PAYLOAD_FIXED_BYTES &&
                 h.checksum == hash_bytes(file + sizeof(h), payload, HASH_BASIS);
    if (!valid) {
        shader_binary_free_owner(file);
        return false;
    }
    ShaderBinary b;
    memset(&b, 0, sizeof(b));
    ReadCursor c = {file + sizeof(h), file + sizeof(h) + payload};
    u32 dxil_size = 0, writes_depth = 0, empty_structure = 0;
    valid = take(&c, &dxil_size, 4) && dxil_size == payload - PAYLOAD_FIXED_BYTES &&
            take(&c, &b.vertex_element_mask, 4) && take(&c, &b.ps_target_mask, 4) &&
            take(&c, &writes_depth, 4) && take(&c, &b.sampler_count, 4) &&
            b.sampler_count <= SHADER_MAX_INLINE_SAMPLERS && take(&c, &b.vs_param_mask, 4) &&
            take(&c, &empty_structure, 4) && take(&c, b.element_format, sizeof(b.element_format)) &&
            take(&c, b.table_reach, sizeof(b.table_reach)) && take(&c, b.samplers, sizeof(b.samplers)) &&
            (usize)(c.end - c.at) == dxil_size;
    if (!valid) {
        shader_binary_free_owner(file);
        return false;
    }
    b.dxil = (void*)c.at;
    b.dxil_owner = file;
    b.dxil_size = dxil_size;
    b.ps_writes_depth = (writes_depth & 1u) != 0;
    b.writes_memory = (writes_depth & 2u) ? (writes_depth & 4u) != 0 : true;
    b.empty_acceleration_structure = empty_structure != 0;
    *out = b;
    return true;
}

static bool pack_append_bytes(u64 key, u32 code_size, u32 payload_size, const u8* record, usize total_bytes) {
    AcquireSRWLockExclusive(&g_cache.pack_lock);
    bool ok = false;
    if (g_cache.pack_writable && g_cache.pack_file != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG)g_cache.pack_write_pos;
        DWORD written = 0;
        if (SetFilePointerEx(g_cache.pack_file, at, nullptr, FILE_BEGIN) &&
            WriteFile(g_cache.pack_file, record, (DWORD)total_bytes, &written, nullptr) &&
            written == (DWORD)total_bytes) {
            u64 off = g_cache.pack_write_pos;
            g_cache.pack_write_pos += total_bytes;
            if (g_cache.pack_idx_file != INVALID_HANDLE_VALUE) {
                PackIndexRecord rec = {key, off, code_size, payload_size, 0};
                rec.check = pack_idx_check(rec);
                LARGE_INTEGER z = {};
                DWORD iwr = 0;
                if (!SetFilePointerEx(g_cache.pack_idx_file, z, nullptr, FILE_END) ||
                    !WriteFile(g_cache.pack_idx_file, &rec, sizeof(rec), &iwr, nullptr) ||
                    iwr != sizeof(rec)) {
                    CloseHandle(g_cache.pack_idx_file);
                    g_cache.pack_idx_file = INVALID_HANDLE_VALUE;
                }
            }
            // A written record that couldn't be indexed isn't reloadable this run.
            // Let the caller try the individual-file fallback before dropping ownership.
            ok = pack_index_put_locked(key, code_size, off, payload_size);
        }
    }
    ReleaseSRWLockExclusive(&g_cache.pack_lock);
    return ok;
}

bool shader_cache_store(u64 key, u32 code_size, const ShaderBinary& b) {
    if (!g_cache.open || !b.dxil || !b.dxil_size || b.dxil_size > PROGRAM_MAX_FILE / 2)
        return false;
    usize payload = PAYLOAD_FIXED_BYTES + b.dxil_size;
    usize total = sizeof(ProgramHeader) + payload;
    u8* file = (u8*)malloc(total);
    if (!file)
        return false;
    Cursor c = {file + sizeof(ProgramHeader), file + total};
    put_u32(&c, (u32)b.dxil_size);
    put_u32(&c, b.vertex_element_mask);
    put_u32(&c, b.ps_target_mask);
    put_u32(&c, (b.ps_writes_depth ? 1u : 0u) | 2u | (b.writes_memory ? 4u : 0u));
    put_u32(&c, b.sampler_count);
    put_u32(&c, b.vs_param_mask);
    put_u32(&c, b.empty_acceleration_structure ? 1u : 0u);
    put(&c, b.element_format, sizeof(b.element_format));
    put(&c, b.table_reach, sizeof(b.table_reach));
    put(&c, b.samplers, sizeof(b.samplers));
    put(&c, b.dxil, b.dxil_size);
    ProgramHeader h = {PROGRAM_MAGIC,
                       PROGRAM_FORMAT,
                       g_cache.generation,
                       key,
                       code_size,
                       (u32)payload,
                       hash_bytes(file + sizeof(h), payload, HASH_BASIS)};
    memcpy(file, &h, sizeof(h));

    bool ok = pack_append_bytes(key, code_size, (u32)payload, file, total);
    if (!ok) {
        // Fallback for read-only helpers or pack write failure: atomic per-program .prog file.
        wchar_t temp[MAX_PATH], path[MAX_PATH];
        wchar_t suffix[32];
        _snwprintf(suffix, ARRAY_COUNT(suffix), L".%lu.tmp", GetCurrentThreadId());
        program_path(temp, key, suffix);
        program_path(path, key, L".prog");
        HANDLE f = CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            ok = WriteFile(f, file, (DWORD)total, &written, nullptr) && written == (DWORD)total;
            CloseHandle(f);
            ok = ok && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING);
            if (!ok)
                DeleteFileW(temp);
        }
    }
    free(file);
    return ok;
}

struct PackRecordLocation {
    u64 offset;
    u32 payload_size;
};

static bool shader_cache_load_impl(u64 key, u32 code_size, ShaderBinary* out, PackRecordLocation* location) {
    if (location)
        *location = {};
    if (!g_cache.open)
        return false;
    // Indexed lookup in programs.pack, read at its offset.
    u64 offset = 0;
    u32 payload_size = 0;
    HANDLE read_file = INVALID_HANDLE_VALUE;
    bool counted = false;
    AcquireSRWLockShared(&g_cache.pack_lock);
    bool found = pack_index_get_locked(key, code_size, &offset, &payload_size);
    if (found) {
        read_file = g_cache.pack_read_file; // snapshot; pack_close_locked drains in-flight reads first
        if (read_file != INVALID_HANDLE_VALUE) {
            InterlockedIncrement(&g_cache.pack_reads_in_flight); // under the lock: close cannot miss it
            counted = true;
        }
    }
    ReleaseSRWLockShared(&g_cache.pack_lock);
    if (found) {
        usize total = sizeof(ProgramHeader) + (usize)payload_size;
        u8* buf = (u8*)shader_binary_alloc(total);
        if (buf) {
            bool got = false;
            HANDLE event = nullptr;
            if (read_file != INVALID_HANDLE_VALUE)
                event = pack_event_checkout(); // manual-reset, pooled for the cache's lifetime
            if (event) {
                // Concurrent indexed reads at explicit offsets: no seek, no lock. Appends only
                // extend the file past indexed records, so an indexed offset never moves. Each
                // chunk's OVERLAPPED lives until its own completion (event + GetOverlappedResult);
                // the buffer is not touched or freed before that.
                usize done = 0;
                got = true;
                while (done < total && got) {
                    OVERLAPPED ov = {};
                    ov.hEvent = event;
                    ov.Offset = (DWORD)(offset + done);
                    ov.OffsetHigh = (DWORD)((offset + done) >> 32);
                    DWORD read = 0;
                    BOOL completed = ReadFile(read_file, buf + done, (DWORD)(total - done), &read, &ov);
                    if (!completed && GetLastError() == ERROR_IO_PENDING)
                        completed = GetOverlappedResult(read_file, &ov, &read, TRUE);
                    if (completed) {
                        done += read;
                        got = read > 0;
                    } else {
                        got = false;
                    }
                }
                pack_event_checkin(event); // before the in-flight decrement below
            } else {
                // No event (checkout failed) or no read handle: drop the in-flight registration
                // BEFORE taking the exclusive lock — pack_close_locked holds it while draining
                // the count, so waiting on it here would deadlock against a concurrent close.
                // The fallback re-looks-up the indexed offset under the exclusive lock, so a
                // close/reopen in between cannot redirect the read (decode's checksum then
                // validates generation/key as usual); concurrent reopen is not otherwise promised.
                if (counted) {
                    pack_read_done();
                    counted = false;
                }
                AcquireSRWLockExclusive(&g_cache.pack_lock);
                u64 again_offset = 0;
                u32 again_payload = 0;
                if (g_cache.pack_file != INVALID_HANDLE_VALUE &&
                    pack_index_get_locked(key, code_size, &again_offset, &again_payload) &&
                    again_offset == offset && again_payload == payload_size) {
                    LARGE_INTEGER at;
                    at.QuadPart = (LONGLONG)offset;
                    DWORD read = 0;
                    got = SetFilePointerEx(g_cache.pack_file, at, nullptr, FILE_BEGIN) &&
                          ReadFile(g_cache.pack_file, buf, (DWORD)total, &read, nullptr) &&
                          read == (DWORD)total;
                }
                ReleaseSRWLockExclusive(&g_cache.pack_lock);
            }
            if (counted)
                pack_read_done();
            // decode takes ownership of buf on both success (transfer) and failure (free).
            if (got && decode_program_owned(buf, total, key, code_size, out)) {
                if (location)
                    *location = {offset, payload_size};
                return true;
            }
            if (!got)
                shader_binary_free_owner(buf);
        } else if (counted) {
            pack_read_done();
        }
        // Pack record was damaged; fall through in case a valid legacy .prog exists.
    }

    // Legacy fallback: individual <key>.prog file (transparently migrated into programs.pack on hit).
    wchar_t path[MAX_PATH];
    program_path(path, key, L".prog");
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size;
    u8* file = nullptr;
    DWORD read = 0;
    bool whole = GetFileSizeEx(f, &size) && size.QuadPart > (LONGLONG)sizeof(ProgramHeader) &&
                 size.QuadPart <= PROGRAM_MAX_FILE &&
                 (file = (u8*)shader_binary_alloc((usize)size.QuadPart)) != nullptr &&
                 ReadFile(f, file, (DWORD)size.QuadPart, &read, nullptr) && read == (DWORD)size.QuadPart;
    CloseHandle(f);
    if (!whole) {
        shader_binary_free_owner(file);
        return false;
    }
    bool ok = decode_program_owned(file, (usize)size.QuadPart, key, code_size, out); // takes ownership
    if (ok)
        pack_append_bytes(key, code_size, (u32)((usize)size.QuadPart - sizeof(ProgramHeader)),
                          (const u8*)out->dxil_owner, (usize)size.QuadPart);
    return ok;
}

bool shader_cache_load(u64 key, u32 code_size, ShaderBinary* out) {
    return shader_cache_load_impl(key, code_size, out, nullptr);
}

// Warm-up metadata describes a previously validated read of the same pack record. The runtime
// always uses shader_cache_load; neither a shader nor a pipeline blob is supplied from these hints.
struct ShaderPackStamp {
    u64 generation, volume, file_id[2], size;
    s64 created, written, changed;
};
static_assert(sizeof(ShaderPackStamp) == 64);

static bool shader_pack_stamp(ShaderPackStamp* stamp) {
    *stamp = {};
    FILE_ID_INFO id = {};
    FILE_BASIC_INFO basic = {};
    FILE_STANDARD_INFO standard = {};
    wchar_t volume_path[MAX_PATH] = {}, filesystem[16] = {};
    // File identity and change times on network/unsupported filesystems may not have the same
    // semantics as a local Windows pack. Retain the ordinary checksum path there.
    if (!g_cache.open || !GetVolumePathNameW(g_cache.folder, volume_path, ARRAY_COUNT(volume_path)) ||
        GetDriveTypeW(volume_path) != DRIVE_FIXED)
        return false;
    AcquireSRWLockShared(&g_cache.pack_lock);
    HANDLE f = g_cache.pack_read_file;
    bool ok = g_cache.open && f != INVALID_HANDLE_VALUE &&
              GetVolumeInformationByHandleW(f, nullptr, 0, nullptr, nullptr, nullptr,
                                            filesystem, ARRAY_COUNT(filesystem)) &&
              (!_wcsicmp(filesystem, L"NTFS") || !_wcsicmp(filesystem, L"ReFS")) &&
              GetFileInformationByHandleEx(f, FileIdInfo, &id, sizeof(id)) &&
              GetFileInformationByHandleEx(f, FileBasicInfo, &basic, sizeof(basic)) &&
              GetFileInformationByHandleEx(f, FileStandardInfo, &standard, sizeof(standard)) &&
              !standard.DeletePending && !standard.Directory && standard.EndOfFile.QuadPart >= 0;
    if (ok) {
        stamp->generation = g_cache.generation;
        stamp->volume = id.VolumeSerialNumber;
        memcpy(stamp->file_id, id.FileId.Identifier, sizeof(stamp->file_id));
        stamp->size = (u64)standard.EndOfFile.QuadPart;
        stamp->created = basic.CreationTime.QuadPart;
        stamp->written = basic.LastWriteTime.QuadPart;
        stamp->changed = basic.ChangeTime.QuadPart;
        ok = stamp->volume && (stamp->file_id[0] || stamp->file_id[1]) && stamp->created &&
             stamp->written && stamp->changed;
    }
    ReleaseSRWLockShared(&g_cache.pack_lock);
    return ok;
}

static bool warm_location(u64 key, u32 code_size, PackRecordLocation* out) {
    AcquireSRWLockShared(&g_cache.pack_lock);
    bool ok = g_cache.open && g_cache.pack_read_file != INVALID_HANDLE_VALUE &&
              pack_index_get_locked(key, code_size, &out->offset, &out->payload_size);
    ReleaseSRWLockShared(&g_cache.pack_lock);
    return ok;
}

#define WARM_METADATA_FILE L"warm-programs.idx"
#define WARM_METADATA_MAGIC 0x4d57534cu
#define WARM_METADATA_FORMAT 1u
#define WARM_METADATA_LIMIT (1u << 17)

struct WarmMetadataHeader {
    u32 magic, format;
    ShaderPackStamp stamp;
    u32 count, record_bytes;
    u64 check;
};
struct WarmMetadataRecord {
    u64 key, offset;
    u32 code_size, payload_size, graphics, pad;
    ShaderWarmMetadata metadata;
    u64 check;
};
static_assert(sizeof(WarmMetadataHeader) == 88);
static_assert(sizeof(WarmMetadataRecord) == 192);

// The loaded sorted records are immutable while the parallel readers borrow them. New validated
// records go into a separate append array under the lock, compacted at the end of warm-up.
static struct {
    SRWLOCK lock;
    bool active, invalidated;
    ShaderPackStamp stamp;
    WarmMetadataRecord* known;
    u32 known_count;
    WarmMetadataRecord* additions;
    u32 added_count, added_capacity;
} g_warm_metadata = {SRWLOCK_INIT};

static u64 warm_header_check(const WarmMetadataHeader& h) {
    return hash_bytes(&h, offsetof(WarmMetadataHeader, check), HASH_BASIS);
}
static u64 warm_record_check(const WarmMetadataRecord& r) {
    return hash_bytes(&r, offsetof(WarmMetadataRecord, check), HASH_BASIS ^ g_warm_metadata.stamp.generation);
}
static bool warm_record_valid(const WarmMetadataRecord& r) {
    const auto& s = g_warm_metadata.stamp;
    return r.graphics <= 1 && !r.pad && !r.metadata.reserved &&
           r.payload_size > PAYLOAD_FIXED_BYTES &&
           r.payload_size <= PROGRAM_MAX_FILE - sizeof(ProgramHeader) &&
           r.metadata.dxil_size == r.payload_size - PAYLOAD_FIXED_BYTES &&
           r.offset <= s.size && sizeof(ProgramHeader) + (u64)r.payload_size <= s.size - r.offset &&
           r.check == warm_record_check(r);
}
static int warm_compare(const void* a, const void* b) {
    const auto& x = *(const WarmMetadataRecord*)a;
    const auto& y = *(const WarmMetadataRecord*)b;
    if (x.key != y.key)
        return x.key < y.key ? -1 : 1;
    if (x.code_size != y.code_size)
        return x.code_size < y.code_size ? -1 : 1;
    if (x.graphics != y.graphics)
        return x.graphics < y.graphics ? -1 : 1;
    return 0;
}
// A checksummed but conflicting duplicate key is not a trustworthy hint.
static u32 warm_compact(WarmMetadataRecord* records, u32 count) {
    qsort(records, count, sizeof(WarmMetadataRecord), warm_compare);
    u32 kept = 0;
    for (u32 i = 0; i < count;) {
        u32 end = i + 1;
        bool equal = true;
        while (end < count && !warm_compare(&records[i], &records[end])) {
            equal &= !memcmp(&records[i], &records[end], sizeof(WarmMetadataRecord));
            end++;
        }
        if (equal)
            records[kept++] = records[i];
        i = end;
    }
    return kept;
}

static void warm_metadata_clear_locked() {
    free(g_warm_metadata.known);
    free(g_warm_metadata.additions);
    g_warm_metadata.known = g_warm_metadata.additions = nullptr;
    g_warm_metadata.known_count = g_warm_metadata.added_count = g_warm_metadata.added_capacity = 0;
    g_warm_metadata.active = g_warm_metadata.invalidated = false;
    g_warm_metadata.stamp = {};
}

void shader_cache_warm_begin() {
    ShaderPackStamp stamp = {};
    bool ok = shader_pack_stamp(&stamp);
    AcquireSRWLockExclusive(&g_warm_metadata.lock);
    warm_metadata_clear_locked();
    if (!ok) {
        ReleaseSRWLockExclusive(&g_warm_metadata.lock);
        return;
    }
    g_warm_metadata.active = true;
    g_warm_metadata.stamp = stamp;
    wchar_t path[MAX_PATH];
    int chars = _snwprintf(path, MAX_PATH, L"%s%s", g_cache.folder, WARM_METADATA_FILE);
    HANDLE f = (chars < 0 || chars >= MAX_PATH) ? INVALID_HANDLE_VALUE
        : CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                      OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        WarmMetadataHeader h = {};
        LARGE_INTEGER size = {};
        DWORD read = 0;
        bool valid = GetFileSizeEx(f, &size) && ReadFile(f, &h, sizeof(h), &read, nullptr) &&
                     read == sizeof(h) && h.magic == WARM_METADATA_MAGIC && h.format == WARM_METADATA_FORMAT &&
                     h.record_bytes == sizeof(WarmMetadataRecord) && h.count <= WARM_METADATA_LIMIT &&
                     size.QuadPart == (LONGLONG)(sizeof(h) + (u64)h.count * sizeof(WarmMetadataRecord)) &&
                     !memcmp(&h.stamp, &stamp, sizeof(stamp)) && h.check == warm_header_check(h);
        if (valid && h.count) {
            DWORD bytes = h.count * sizeof(WarmMetadataRecord);
            auto* table = (WarmMetadataRecord*)malloc(bytes);
            if (table && ReadFile(f, table, bytes, &read, nullptr) && read == bytes) {
                u32 count = 0;
                for (u32 i = 0; i < h.count; i++)
                    if (warm_record_valid(table[i]))
                        table[count++] = table[i];
                g_warm_metadata.known = table;
                g_warm_metadata.known_count = warm_compact(table, count);
            } else {
                free(table);
            }
        }
        CloseHandle(f);
    }
    ReleaseSRWLockExclusive(&g_warm_metadata.lock);
}

bool shader_cache_warm_current() {
    ShaderPackStamp now = {};
    bool ok = shader_pack_stamp(&now);
    AcquireSRWLockExclusive(&g_warm_metadata.lock);
    ok = ok && g_warm_metadata.active && !g_warm_metadata.invalidated &&
         !memcmp(&now, &g_warm_metadata.stamp, sizeof(now));
    if (!ok)
        g_warm_metadata.invalidated = true;
    ReleaseSRWLockExclusive(&g_warm_metadata.lock);
    return ok;
}

void shader_cache_warm_end() {
    // All phase readers have joined. Recheck the pack stamp before writing: an append, truncation,
    // timestamp change or unsupported identity leaves the old index harmlessly stale.
    AcquireSRWLockShared(&g_warm_metadata.lock);
    bool active = g_warm_metadata.active;
    ReleaseSRWLockShared(&g_warm_metadata.lock);
    if (!active)
        return;
    ShaderPackStamp stamp = {};
    bool current = shader_pack_stamp(&stamp);
    AcquireSRWLockExclusive(&g_warm_metadata.lock);
    u32 count = g_warm_metadata.known_count + g_warm_metadata.added_count;
    if (current && g_warm_metadata.active && !g_warm_metadata.invalidated && g_warm_metadata.added_count &&
        count <= WARM_METADATA_LIMIT && !memcmp(&stamp, &g_warm_metadata.stamp, sizeof(stamp))) {
        auto* all = (WarmMetadataRecord*)malloc((usize)count * sizeof(WarmMetadataRecord));
        if (all) {
            if (g_warm_metadata.known_count)
                memcpy(all, g_warm_metadata.known,
                       (usize)g_warm_metadata.known_count * sizeof(WarmMetadataRecord));
            memcpy(all + g_warm_metadata.known_count, g_warm_metadata.additions,
                   (usize)g_warm_metadata.added_count * sizeof(WarmMetadataRecord));
            u32 kept = warm_compact(all, count);
            wchar_t path[MAX_PATH], temp[MAX_PATH];
            int chars = _snwprintf(path, MAX_PATH, L"%s%s", g_cache.folder, WARM_METADATA_FILE);
            int temp_chars = _snwprintf(temp, MAX_PATH, L"%s%s.%lu.tmp", g_cache.folder, WARM_METADATA_FILE,
                                        GetCurrentProcessId());
            HANDLE f = (chars < 0 || chars >= MAX_PATH || temp_chars < 0 || temp_chars >= MAX_PATH)
                ? INVALID_HANDLE_VALUE
                : CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (f != INVALID_HANDLE_VALUE) {
                WarmMetadataHeader h = {WARM_METADATA_MAGIC, WARM_METADATA_FORMAT, stamp,
                                        kept, sizeof(WarmMetadataRecord)};
                h.check = warm_header_check(h);
                DWORD written = 0, bytes = kept * sizeof(WarmMetadataRecord);
                bool ok = WriteFile(f, &h, sizeof(h), &written, nullptr) && written == sizeof(h) &&
                          (!bytes || (WriteFile(f, all, bytes, &written, nullptr) && written == bytes));
                CloseHandle(f);
                if (ok)
                    ok = MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING);
                if (!ok)
                    DeleteFileW(temp);
            }
            free(all);
        }
    }
    warm_metadata_clear_locked();
    ReleaseSRWLockExclusive(&g_warm_metadata.lock);
}

bool shader_cache_warm_load(u64 key, u32 code_size, bool graphics, ShaderWarmMetadata* out,
                            bool allow_hint, bool* hinted) {
    memset(out, 0, sizeof(*out));
    *hinted = false;
    PackRecordLocation location = {};
    if (allow_hint && warm_location(key, code_size, &location)) {
        AcquireSRWLockShared(&g_warm_metadata.lock);
        WarmMetadataRecord wanted = {};
        wanted.key = key;
        wanted.code_size = code_size;
        wanted.graphics = graphics;
        auto* slot = g_warm_metadata.active && !g_warm_metadata.invalidated && g_warm_metadata.known_count
            ? (const WarmMetadataRecord*)bsearch(&wanted, g_warm_metadata.known,
                g_warm_metadata.known_count, sizeof(WarmMetadataRecord), warm_compare) : nullptr;
        bool hit = slot && slot->offset == location.offset && slot->payload_size == location.payload_size;
        if (hit) {
            *hinted = true;
            *out = slot->metadata;
        }
        ReleaseSRWLockShared(&g_warm_metadata.lock);
        if (hit)
            return true; // owning warm-up checks the full pack stamp before acting
    }
    ShaderBinary b = {};
    if (!shader_cache_load_impl(key, code_size, &b, &location))
        return false;
    out->dxil_size = (u32)b.dxil_size;
    out->digest = hash_bytes(b.dxil, b.dxil_size, graphics ? 1 : HASH_BASIS);
    out->vs_param_mask = b.vs_param_mask;
    out->vertex_element_mask = b.vertex_element_mask;
    memcpy(out->element_format, b.element_format, sizeof(out->element_format));
    shader_binary_free(&b);
    // Only the pack path sets a location, and only after decode_program_owned checked the full
    // payload. A legacy .prog hit may migrate into the pack, but cannot certify its new location.
    if (location.payload_size) {
        AcquireSRWLockExclusive(&g_warm_metadata.lock);
        if (g_warm_metadata.active && !g_warm_metadata.invalidated &&
            g_warm_metadata.added_count + g_warm_metadata.known_count < WARM_METADATA_LIMIT) {
            WarmMetadataRecord r = {};
            r.key = key;
            r.code_size = code_size;
            r.offset = location.offset;
            r.payload_size = location.payload_size;
            r.graphics = graphics;
            r.metadata = *out;
            r.check = warm_record_check(r);
            if (warm_record_valid(r)) {
                if (g_warm_metadata.added_count == g_warm_metadata.added_capacity) {
                    u32 capacity = g_warm_metadata.added_capacity ? g_warm_metadata.added_capacity * 2 : 256;
                    auto* grown = (WarmMetadataRecord*)realloc(g_warm_metadata.additions,
                                                               (usize)capacity * sizeof(WarmMetadataRecord));
                    if (grown) {
                        g_warm_metadata.additions = grown;
                        g_warm_metadata.added_capacity = capacity;
                    }
                }
                if (g_warm_metadata.added_count < g_warm_metadata.added_capacity)
                    g_warm_metadata.additions[g_warm_metadata.added_count++] = r;
            }
        }
        ReleaseSRWLockExclusive(&g_warm_metadata.lock);
    }
    return true;
}

// --- pruning -----------------------------------------------------------------------------------------

static bool is_generation_name(const wchar_t* name) {
    for (u32 i = 0; i < 16; i++)
        if (!iswxdigit(name[i]))
            return false;
    return name[16] == 0;
}

// Deletes `folder` with everything in it (generations hold the pipeline store's pipelines\<driver>
// folders); `depth` bounds the recursion. Whether the folder is gone.
static bool remove_folder(const wchar_t* folder, u32 depth = 4) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s\\*", folder);
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
                continue;
            _snwprintf(path, MAX_PATH, L"%s\\%s", folder, fd.cFileName);
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                DeleteFileW(path);
            else if (depth && !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                remove_folder(path, depth - 1);
        } while (FindNextFileW(find, &fd));
        FindClose(find);
    }
    return RemoveDirectoryW(folder) != 0;
}

#define PRUNE_MAX_KEEP 8

// Calls `visit(name, last write time, context)` for each generation folder under the root other than
// the open one. False if the root can't be listed.
static bool for_other_generations(void (*visit)(const wchar_t* name, u64 written, void* context),
                                  void* context) {
    wchar_t pattern[MAX_PATH], current[17];
    _snwprintf(pattern, MAX_PATH, L"%s*", g_cache.root);
    _snwprintf(current, ARRAY_COUNT(current), L"%016llx", (unsigned long long)g_cache.generation);
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return false;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !is_generation_name(fd.cFileName) ||
            _wcsicmp(fd.cFileName, current) == 0)
            continue;
        u64 written = ((u64)fd.ftLastWriteTime.dwHighDateTime << 32) | fd.ftLastWriteTime.dwLowDateTime;
        visit(fd.cFileName, written, context);
    } while (FindNextFileW(find, &fd));
    FindClose(find);
    return true;
}

struct Pruning {
    u32 keep;
    u32 newest_count;
    u64 newest[PRUNE_MAX_KEEP]; // last write times of the most recently used, newest first
    u64 oldest_allowed;         // folders written before this go
    u32 removed;
};

static void note_generation(const wchar_t*, u64 written, void* context) {
    Pruning* p = (Pruning*)context;
    u32 at = p->newest_count < p->keep ? p->newest_count++ : p->keep;
    for (; at > 0 && p->newest[at - 1] < written; at--)
        if (at < p->keep)
            p->newest[at] = p->newest[at - 1];
    if (at < p->keep)
        p->newest[at] = written;
}

static void prune_generation(const wchar_t* name, u64 written, void* context) {
    Pruning* p = (Pruning*)context;
    if (written >= p->oldest_allowed)
        return;
    wchar_t path[MAX_PATH];
    _snwprintf(path, MAX_PATH, L"%s%s", g_cache.root, name);
    if (remove_folder(path))
        p->removed++;
}

u32 shader_cache_prune(u32 max_age_days, u32 keep) {
    if (!g_cache.open)
        return 0;
    Pruning p = {};
    p.keep = keep < PRUNE_MAX_KEEP ? keep : PRUNE_MAX_KEEP;
    if (p.keep && !for_other_generations(note_generation, &p))
        return 0;
    FILETIME now_ft;
    GetSystemTimeAsFileTime(&now_ft);
    u64 now = ((u64)now_ft.dwHighDateTime << 32) | now_ft.dwLowDateTime;
    u64 max_age = (u64)max_age_days * 24 * 3600 * 10000000ull; // FILETIME counts 100 ns
    p.oldest_allowed = max_age < now ? now - max_age + 1 : 0;
    // Every build of the translator is a generation of its own, so developers make many: past the
    // few most recently used, the rest go whatever their age.
    if (p.newest_count == p.keep) {
        u64 kept = p.keep ? p.newest[p.keep - 1] : ~0ull;
        if (kept > p.oldest_allowed)
            p.oldest_allowed = kept;
    }
    for_other_generations(prune_generation, &p);
    return p.removed;
}

// --- records -----------------------------------------------------------------------------------------

static u64 record_check(const CacheRecord& r) {
    return hash_bytes(&r, sizeof(r), HASH_BASIS ^ g_cache.generation);
}

static bool write_at(HANDLE f, u64 offset, const void* data, u32 size) {
    LARGE_INTEGER at;
    at.QuadPart = (LONGLONG)offset;
    DWORD written = 0;
    return SetFilePointerEx(f, at, nullptr, FILE_BEGIN) && WriteFile(f, data, size, &written, nullptr) &&
           written == size;
}

u32 shader_cache_read_records(CacheRecord* out, u32 capacity) {
    HANDLE f = g_cache.records;
    if (!g_cache.open || f == INVALID_HANDLE_VALUE)
        return 0;
    AcquireSRWLockExclusive(&g_cache.records_lock);
    LARGE_INTEGER start = {};
    SetFilePointerEx(f, start, nullptr, FILE_BEGIN);
    RecordsHeader h = {};
    DWORD read = 0;
    u32 count = 0;
    u64 valid_end = 0;
    if (ReadFile(f, &h, sizeof(h), &read, nullptr) && read == sizeof(h) && h.magic == RECORDS_MAGIC &&
        h.format == RECORDS_FORMAT && h.generation == g_cache.generation) {
        valid_end = sizeof(h);
        StoredRecord batch[256];
        bool more = true;
        while (more && count < capacity) {
            if (!ReadFile(f, batch, sizeof(batch), &read, nullptr) || read == 0)
                break;
            u32 n = read / sizeof(StoredRecord);
            more = read == sizeof(batch);
            for (u32 i = 0; i < n && count < capacity; i++) {
                if (batch[i].check != record_check(batch[i].record)) {
                    more = false;
                    break;
                }
                out[count++] = batch[i].record;
                valid_end += sizeof(StoredRecord);
            }
            if (n * sizeof(StoredRecord) != read)
                more = false; // a partial record: the tail of an interrupted append
        }
    }
    // A log of another generation or format, or a damaged tail, is cut back to what was read; past
    // `capacity`, the rest is dropped too (the log only ever grows by what is new to the reader).
    bool ok = true;
    if (valid_end == 0) {
        RecordsHeader fresh = {RECORDS_MAGIC, RECORDS_FORMAT, g_cache.generation};
        ok = write_at(f, 0, &fresh, sizeof(fresh));
        valid_end = sizeof(fresh);
    }
    LARGE_INTEGER end;
    end.QuadPart = (LONGLONG)valid_end;
    ok = ok && SetFilePointerEx(f, end, nullptr, FILE_BEGIN) && SetEndOfFile(f);
    if (!ok) {
        CloseHandle(f);
        g_cache.records = INVALID_HANDLE_VALUE;
    }
    ReleaseSRWLockExclusive(&g_cache.records_lock);
    return count;
}

bool shader_cache_append_record(const CacheRecord& record) {
    if (!g_cache.open)
        return false;
    StoredRecord s;
    memset(&s, 0, sizeof(s));
    s.record = record;
    s.check = record_check(s.record);
    AcquireSRWLockExclusive(&g_cache.records_lock);
    bool ok = false;
    HANDLE f = g_cache.records;
    if (f != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER zero = {};
        DWORD written = 0;
        ok = SetFilePointerEx(f, zero, nullptr, FILE_END) && WriteFile(f, &s, sizeof(s), &written, nullptr) &&
             written == sizeof(s);
    }
    ReleaseSRWLockExclusive(&g_cache.records_lock);
    return ok;
}
