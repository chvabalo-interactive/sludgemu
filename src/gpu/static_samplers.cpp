#include "gpu/static_samplers.h"

#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "common/log.h"

#define FILE_MAGIC  0x53534c53u // "SLSS"
#define FILE_FORMAT 1u
#define FILE_NAME   L"static_samplers.bin"
#define FILE_MAX    (16u << 20) // a title has hundreds of distinct samplers at most

// --- records -----------------------------------------------------------------------------------------

static u32 f32_bits(f32 v) {
    u32 bits;
    memcpy(&bits, &v, 4);
    return bits;
}

static f32 bits_f32(u32 bits) {
    f32 v;
    memcpy(&v, &bits, 4);
    return v;
}

void sampler_record_from_desc(const D3D12_STATIC_SAMPLER_DESC1& d, SamplerRecord* out) {
    memset(out, 0, sizeof(*out));
    out->filter = (u32)d.Filter;
    out->address[0] = (u32)d.AddressU;
    out->address[1] = (u32)d.AddressV;
    out->address[2] = (u32)d.AddressW;
    out->mip_bias = f32_bits(d.MipLODBias);
    out->max_anisotropy = d.MaxAnisotropy;
    out->comparison = (u32)d.ComparisonFunc;
    out->border_color = (u32)d.BorderColor;
    out->min_lod = f32_bits(d.MinLOD);
    out->max_lod = f32_bits(d.MaxLOD);
    out->visibility = (u32)d.ShaderVisibility;
    out->flags = (u32)d.Flags;
}

void sampler_record_to_desc(const SamplerRecord& r, u32 shader_register, D3D12_STATIC_SAMPLER_DESC1* out) {
    memset(out, 0, sizeof(*out));
    out->Filter = (D3D12_FILTER)r.filter;
    out->AddressU = (D3D12_TEXTURE_ADDRESS_MODE)r.address[0];
    out->AddressV = (D3D12_TEXTURE_ADDRESS_MODE)r.address[1];
    out->AddressW = (D3D12_TEXTURE_ADDRESS_MODE)r.address[2];
    out->MipLODBias = bits_f32(r.mip_bias);
    out->MaxAnisotropy = r.max_anisotropy;
    out->ComparisonFunc = (D3D12_COMPARISON_FUNC)r.comparison;
    out->BorderColor = (D3D12_STATIC_BORDER_COLOR)r.border_color;
    out->MinLOD = bits_f32(r.min_lod);
    out->MaxLOD = bits_f32(r.max_lod);
    out->ShaderRegister = shader_register;
    out->RegisterSpace = 0;
    out->ShaderVisibility = (D3D12_SHADER_VISIBILITY)r.visibility;
    out->Flags = (D3D12_SAMPLER_FLAGS)r.flags;
}

bool sampler_record_equal(const SamplerRecord& a, const SamplerRecord& b) {
    return memcmp(&a, &b, sizeof(a)) == 0;
}

static u64 fnv(u64 h, const void* data, usize size) {
    const u8* b = (const u8*)data;
    for (usize i = 0; i < size; i++)
        h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

static u64 record_hash(const SamplerRecord& r) {
    return fnv(0xcbf29ce484222325ull, &r, sizeof(r));
}

// --- the file format ---------------------------------------------------------------------------------

void sampler_file_header(u8* out) {
    u32 h[4] = {FILE_MAGIC, FILE_FORMAT, (u32)sizeof(SamplerRecord), 0};
    memcpy(out, h, sizeof(h));
}

void sampler_file_entry(const SamplerRecord& r, u8* out) {
    u32 check = (u32)record_hash(r);
    memcpy(out, &r, sizeof(r));
    memcpy(out + sizeof(r), &check, 4);
}

bool sampler_file_parse(const u8* data, usize size, Array<SamplerRecord>* out) {
    if (size == 0)
        return true;
    u32 h[4];
    if (size < SAMPLER_FILE_HEADER_BYTES)
        return false;
    memcpy(h, data, sizeof(h));
    if (h[0] != FILE_MAGIC || h[1] != FILE_FORMAT || h[2] != sizeof(SamplerRecord))
        return false;
    for (usize at = SAMPLER_FILE_HEADER_BYTES; size - at >= SAMPLER_FILE_ENTRY_BYTES;
         at += SAMPLER_FILE_ENTRY_BYTES) {
        SamplerRecord r;
        u32 check;
        memcpy(&r, data + at, sizeof(r));
        memcpy(&check, data + at + sizeof(r), 4);
        if (check != (u32)record_hash(r))
            break; // torn by an interrupted write: the list ends here (later appends replace the rest)
        out->push(r);
    }
    return true;
}

static bool contains(const SamplerRecord* list, u32 count, const SamplerRecord& r) {
    for (u32 i = 0; i < count; i++)
        if (sampler_record_equal(list[i], r))
            return true;
    return false;
}

void sampler_list_merge(const SamplerRecord* known, u32 known_count, const SamplerRecord* file,
                        u32 file_count, const SamplerRecord* found, u32 found_count,
                        Array<SamplerRecord>* adopt, Array<SamplerRecord>* append) {
    for (u32 i = 0; i < file_count; i++)
        if (!contains(known, known_count, file[i]) && !contains(adopt->data, adopt->count, file[i]))
            adopt->push(file[i]);
    // The file normally starts with what this process knows; it lacks some only when it was deleted or
    // damaged meanwhile.
    for (u32 i = 0; i < known_count; i++)
        if (!contains(file, file_count, known[i]) && !contains(append->data, append->count, known[i]))
            append->push(known[i]);
    for (u32 i = 0; i < found_count; i++)
        if (!contains(file, file_count, found[i]) && !contains(known, known_count, found[i]) &&
            !contains(append->data, append->count, found[i]))
            append->push(found[i]);
}

u64 sampler_list_digest(const SamplerRecord* records, u32 count) {
    if (!count)
        return 0;
    return fnv(0xcbf29ce484222325ull, records, (usize)count * sizeof(SamplerRecord));
}

// --- the process's list ------------------------------------------------------------------------------

struct SamplerList {
    SRWLOCK lock;
    ID3D12Device* device;
    bool open;
    bool may_append;
    wchar_t path[MAX_PATH];
    Array<SamplerRecord> records; // in creation order
    Array<u64> hashes;            // record_hash of each, for lookups
    Array<ID3D12RootSignature*> keep;
};

static SamplerList g_list = {SRWLOCK_INIT};

// The file, locked: exclusively to append, shared to read. The lock is on a range past any real data,
// used as a mutex between processes (reads and writes of the records aren't blocked by it).
static HANDLE lock_file(bool exclusive) {
    HANDLE f = CreateFileW(g_list.path, exclusive ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           exclusive ? OPEN_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return nullptr;
    OVERLAPPED at = {};
    at.OffsetHigh = 0x7FFFFFFF;
    if (!LockFileEx(f, exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0, 0, 1, 0, &at)) {
        CloseHandle(f);
        return nullptr;
    }
    return f;
}

static void unlock_file(HANDLE f) {
    OVERLAPPED at = {};
    at.OffsetHigh = 0x7FFFFFFF;
    UnlockFileEx(f, 0, 1, 0, &at);
    CloseHandle(f);
}

// The records in the locked file (none if it is empty). False if it can't be read or isn't ours.
static bool read_records(HANDLE f, Array<SamplerRecord>* out, usize* size_out) {
    LARGE_INTEGER size;
    if (!GetFileSizeEx(f, &size) || size.QuadPart > FILE_MAX)
        return false;
    *size_out = (usize)size.QuadPart;
    if (size.QuadPart == 0)
        return true;
    u8* data = (u8*)malloc((usize)size.QuadPart);
    if (!data)
        return false;
    LARGE_INTEGER zero = {};
    DWORD read = 0;
    bool ok = SetFilePointerEx(f, zero, nullptr, FILE_BEGIN) &&
              ReadFile(f, data, (DWORD)size.QuadPart, &read, nullptr) && read == (DWORD)size.QuadPart &&
              sampler_file_parse(data, (usize)size.QuadPart, out);
    free(data);
    return ok;
}

// Creates `r` in a root signature of its own on `g_list.device`, kept for the process (under the list's lock).
static void create_sampler_signature(const SamplerRecord& r) {
    if (!g_list.device)
        return;
    D3D12_STATIC_SAMPLER_DESC1 sampler;
    sampler_record_to_desc(r, 0, &sampler);
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC d = {};
    d.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
    d.Desc_1_2.NumStaticSamplers = 1;
    d.Desc_1_2.pStaticSamplers = &sampler;
    ID3DBlob* blob = nullptr;
    ID3DBlob* error = nullptr;
    ID3D12RootSignature* rs = nullptr;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&d, &blob, &error);
    if (SUCCEEDED(hr))
        hr = g_list.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                IID_PPV_ARGS(&rs));
    if (blob)
        blob->Release();
    if (error)
        error->Release();
    if (FAILED(hr)) {
        // The device lacks the feature (a list from another adapter): the title's own root signatures
        // with it are refused too.
        LOG_W_ONCE("gpu",
                   "static sampler list: a listed sampler (filter 0x%x, flags 0x%x) can't be created "
                   "(0x%08lx); skipped",
                   r.filter, r.flags, (unsigned long)hr);
        return;
    }
    g_list.keep.push(rs);
}

// Records `r` in creation order and creates its root signature on `g_list.device` (under the list's lock).
static void create(const SamplerRecord& r) {
    g_list.records.push(r);
    g_list.hashes.push(record_hash(r));
    create_sampler_signature(r);
}

static bool known(u64 hash, const SamplerRecord& r) {
    for (u32 i = 0; i < g_list.hashes.count; i++)
        if (g_list.hashes[i] == hash && sampler_record_equal(g_list.records[i], r))
            return true;
    return false;
}

void static_samplers_open(ID3D12Device* device, const wchar_t* cache_root, bool may_append) {
    if (!device || !cache_root || !cache_root[0])
        return;
    AcquireSRWLockExclusive(&g_list.lock);
    if (g_list.open) {
        ReleaseSRWLockExclusive(&g_list.lock);
        return;
    }
    usize chars = wcslen(cache_root);
    bool slash = cache_root[chars - 1] == L'\\' || cache_root[chars - 1] == L'/';
    _snwprintf(g_list.path, MAX_PATH, L"%s%s%s", cache_root, slash ? L"" : L"\\", FILE_NAME);
    g_list.path[MAX_PATH - 1] = 0;
    g_list.device = device;
    g_list.may_append = may_append;
    g_list.open = true;
    Array<SamplerRecord> listed = {};
    usize size = 0;
    HANDLE f = lock_file(false);
    if (f) {
        if (!read_records(f, &listed, &size)) {
            LOG_W("gpu", "static sampler list %ls can't be read; %s", g_list.path,
                  may_append ? "started again" : "ignored");
            listed.count = 0;
        }
        unlock_file(f);
    }
    for (u32 i = 0; i < listed.count; i++)
        if (!known(record_hash(listed[i]), listed[i]))
            create(listed[i]);
    if (listed.count)
        LOG_I("gpu", "static sampler list: %u samplers created in their listed order", g_list.records.count);
    listed.release();
    ReleaseSRWLockExclusive(&g_list.lock);
}

void static_samplers_rebind(ID3D12Device* device) {
    AcquireSRWLockExclusive(&g_list.lock);
    if (!g_list.open) {
        ReleaseSRWLockExclusive(&g_list.lock);
        return;
    }
    for (u32 i = 0; i < g_list.keep.count; i++)
        if (g_list.keep[i])
            g_list.keep[i]->Release();
    g_list.keep.clear();
    g_list.device = device;
    if (device) {
        for (u32 i = 0; i < g_list.records.count; i++)
            create_sampler_signature(g_list.records[i]);
    }
    ReleaseSRWLockExclusive(&g_list.lock);
}

// Appends `found` (records this process doesn't know) to the file and creates them, after what other
// processes appended meanwhile. Under the list's lock.
static void list_found(const SamplerRecord* found, u32 found_count) {
    Array<SamplerRecord> file = {}, adopt = {}, append = {};
    usize size = 0;
    HANDLE f = g_list.may_append ? lock_file(true) : nullptr;
    bool readable = f && read_records(f, &file, &size);
    if (f && !readable) {
        // Not ours, or damaged: written again from what this process knows.
        LOG_W("gpu", "static sampler list %ls can't be read; written again", g_list.path);
        file.count = 0;
        size = 0;
    }
    sampler_list_merge(g_list.records.data, g_list.records.count, file.data, file.count, found, found_count,
                       &adopt, &append);
    for (u32 i = 0; i < adopt.count; i++)
        create(adopt[i]);
    for (u32 i = 0; i < found_count; i++)
        if (!known(record_hash(found[i]), found[i]))
            create(found[i]);
    if (f && append.count) {
        // Whole entries after the last whole one: a torn tail is overwritten.
        usize header = size == 0 || file.count == 0 ? SAMPLER_FILE_HEADER_BYTES : 0;
        usize bytes = header + (usize)append.count * SAMPLER_FILE_ENTRY_BYTES;
        u8* data = (u8*)malloc(bytes);
        if (data) {
            if (header)
                sampler_file_header(data);
            for (u32 i = 0; i < append.count; i++)
                sampler_file_entry(append[i], data + header + (usize)i * SAMPLER_FILE_ENTRY_BYTES);
            LARGE_INTEGER at;
            at.QuadPart =
                header ? 0 : SAMPLER_FILE_HEADER_BYTES + (LONGLONG)file.count * SAMPLER_FILE_ENTRY_BYTES;
            DWORD written = 0;
            bool ok = SetFilePointerEx(f, at, nullptr, FILE_BEGIN) &&
                      WriteFile(f, data, (DWORD)bytes, &written, nullptr) && written == bytes &&
                      SetEndOfFile(f);
            if (!ok)
                LOG_W_ONCE("gpu", "static sampler list %ls can't be written (error %lu)", g_list.path,
                           GetLastError());
            free(data);
        }
    } else if (g_list.may_append && !f) {
        LOG_W_ONCE("gpu", "static sampler list %ls can't be opened (error %lu); samplers stay unlisted",
                   g_list.path, GetLastError());
    }
    if (f)
        unlock_file(f);
    file.release();
    adopt.release();
    append.release();
}

void static_samplers_note(const D3D12_STATIC_SAMPLER_DESC1* samplers, u32 count) {
    if (!count)
        return;
    SamplerRecord found[64];
    u32 found_count = 0;
    bool more = false;
    AcquireSRWLockShared(&g_list.lock);
    bool open = g_list.open;
    for (u32 i = 0; i < count && open; i++) {
        SamplerRecord r;
        sampler_record_from_desc(samplers[i], &r);
        if (known(record_hash(r), r) || contains(found, found_count, r))
            continue;
        if (found_count == ARRAY_COUNT(found)) {
            more = true;
            break;
        }
        found[found_count++] = r;
    }
    ReleaseSRWLockShared(&g_list.lock);
    if (!found_count)
        return;
    AcquireSRWLockExclusive(&g_list.lock);
    list_found(found, found_count);
    ReleaseSRWLockExclusive(&g_list.lock);
    if (more)
        static_samplers_note(samplers, count); // the rest (rare: more than 64 new at once)
}

void static_samplers_note_signature(const void* blob, usize size) {
    ID3D12VersionedRootSignatureDeserializer* deserializer = nullptr;
    if (!blob ||
        FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))))
        return;
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
    if (SUCCEEDED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_2, &desc)))
        static_samplers_note(desc->Desc_1_2.pStaticSamplers, desc->Desc_1_2.NumStaticSamplers);
    deserializer->Release();
}

u64 static_samplers_digest() {
    AcquireSRWLockShared(&g_list.lock);
    u64 digest = sampler_list_digest(g_list.records.data, g_list.records.count);
    ReleaseSRWLockShared(&g_list.lock);
    return digest;
}
