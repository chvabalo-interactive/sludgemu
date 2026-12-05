// The static sampler list (gpu/static_samplers.h): records from and back to descriptions, the file's
// entries and its torn tail, merging with another process's appends, the digest.

#include <string.h>

#include "gpu/static_samplers.h"
#include "test.h"

static D3D12_STATIC_SAMPLER_DESC1 sampler(D3D12_FILTER filter, f32 bias, u32 reg) {
    D3D12_STATIC_SAMPLER_DESC1 d = {};
    d.Filter = filter;
    d.AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    d.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    d.AddressW = D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    d.MipLODBias = bias;
    d.MaxAnisotropy = 8;
    d.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    d.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE;
    d.MinLOD = 0.5f;
    d.MaxLOD = 1000.0f;
    d.ShaderRegister = reg;
    d.RegisterSpace = 102;
    d.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    d.Flags = D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
    return d;
}

static SamplerRecord record(D3D12_FILTER filter, f32 bias) {
    SamplerRecord r;
    sampler_record_from_desc(sampler(filter, bias, 0), &r);
    return r;
}

static bool same_list(const Array<SamplerRecord>& list, const SamplerRecord* expected, u32 count) {
    if (list.count != count)
        return false;
    for (u32 i = 0; i < count; i++)
        if (!sampler_record_equal(list[i], expected[i]))
            return false;
    return true;
}

void test_static_samplers() {
    // Register and space don't matter; everything else does, and survives the way back.
    SamplerRecord a, a2, b;
    sampler_record_from_desc(sampler(D3D12_FILTER_ANISOTROPIC, 0.25f, 3), &a);
    sampler_record_from_desc(sampler(D3D12_FILTER_ANISOTROPIC, 0.25f, 9), &a2);
    sampler_record_from_desc(sampler(D3D12_FILTER_ANISOTROPIC, 0.5f, 3), &b);
    CHECK(sampler_record_equal(a, a2));
    CHECK(!sampler_record_equal(a, b));
    D3D12_STATIC_SAMPLER_DESC1 back;
    sampler_record_to_desc(a, 7, &back);
    D3D12_STATIC_SAMPLER_DESC1 want = sampler(D3D12_FILTER_ANISOTROPIC, 0.25f, 7);
    want.RegisterSpace = 0;
    CHECK(memcmp(&back, &want, sizeof(want)) == 0);

    // The file: header and entries; a torn or damaged tail ends the list; a foreign file is refused.
    SamplerRecord c = record(D3D12_FILTER_MIN_MAG_MIP_POINT, 0.0f);
    u8 file[SAMPLER_FILE_HEADER_BYTES + 3 * SAMPLER_FILE_ENTRY_BYTES];
    sampler_file_header(file);
    sampler_file_entry(a, file + SAMPLER_FILE_HEADER_BYTES);
    sampler_file_entry(b, file + SAMPLER_FILE_HEADER_BYTES + SAMPLER_FILE_ENTRY_BYTES);
    sampler_file_entry(c, file + SAMPLER_FILE_HEADER_BYTES + 2 * SAMPLER_FILE_ENTRY_BYTES);
    SamplerRecord abc[3] = {a, b, c};
    Array<SamplerRecord> read = {};
    CHECK(sampler_file_parse(file, sizeof(file), &read) && same_list(read, abc, 3));
    read.count = 0;
    CHECK(sampler_file_parse(file, sizeof(file) - 1, &read) && same_list(read, abc, 2));
    read.count = 0;
    file[SAMPLER_FILE_HEADER_BYTES + SAMPLER_FILE_ENTRY_BYTES + 5] ^= 1;
    CHECK(sampler_file_parse(file, sizeof(file), &read) && same_list(read, abc, 1));
    read.count = 0;
    CHECK(sampler_file_parse(file, 0, &read) && read.count == 0);
    file[0] ^= 1;
    CHECK(!sampler_file_parse(file, sizeof(file), &read));
    read.release();

    // Merging: the file has what another process appended after what this one knows (adopted, in file
    // order); new samplers found are appended once each.
    SamplerRecord d = record(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1.0f);
    SamplerRecord e = record(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 2.0f);
    {
        SamplerRecord known[2] = {a, b};
        SamplerRecord on_file[4] = {a, b, c, d};
        SamplerRecord found[4] = {e, d, e, a};
        Array<SamplerRecord> adopt = {}, append = {};
        sampler_list_merge(known, 2, on_file, 4, found, 4, &adopt, &append);
        SamplerRecord want_adopt[2] = {c, d};
        SamplerRecord want_append[1] = {e};
        CHECK(same_list(adopt, want_adopt, 2));
        CHECK(same_list(append, want_append, 1));
        adopt.release();
        append.release();
    }
    {
        // The file was deleted meanwhile: it gets everything this process knows, then what it found.
        SamplerRecord known[2] = {b, a};
        SamplerRecord found[1] = {c};
        Array<SamplerRecord> adopt = {}, append = {};
        sampler_list_merge(known, 2, nullptr, 0, found, 1, &adopt, &append);
        SamplerRecord want_append[3] = {b, a, c};
        CHECK(adopt.count == 0);
        CHECK(same_list(append, want_append, 3));
        adopt.release();
        append.release();
    }

    // The digest follows the order, not only the set.
    SamplerRecord ab[2] = {a, b}, ba[2] = {b, a};
    CHECK(sampler_list_digest(ab, 2) != sampler_list_digest(ba, 2));
    CHECK(sampler_list_digest(ab, 2) == sampler_list_digest(abc, 2));
    CHECK(sampler_list_digest(nullptr, 0) == 0);
    printf("static samplers: records, file entries, merging and digest\n");
}
