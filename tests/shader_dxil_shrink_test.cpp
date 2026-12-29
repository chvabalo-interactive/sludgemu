// DXIL shrink safety: letting go of a program's retained DXIL must reference-release interned
// payloads (a joiner keeps the bytes), free sole-owned payloads exactly once, and still reload
// correctly afterwards. Cache loads own their DXIL (no whole-pack mapping is kept).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "gpu/code_store.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/d3d12_objects.h"
#include "shader/console_container.h"
#include "shader/rdna.h"
#include "test.h"

// shader_programs.cpp queries the device for this; the shrink/reload paths under test never branch
// on it, and gpu.cpp is not linked into the tests.
bool gpu_int64_image_atomics() {
    return false;
}

static ShaderProgram* make_program(u64 key, u32 code_size) {
    ShaderProgram* p = (ShaderProgram*)calloc(1, sizeof(ShaderProgram));
    p->state = PROGRAM_READY;
    p->key = key;
    p->code_size = code_size;
    p->stored = true;
    return p;
}

static bool matches(const ShaderBinary& b, const u8* bytes, usize size) {
    return b.dxil && b.dxil_size == size && memcmp(b.dxil, bytes, size) == 0;
}

// shader_program_quad_mask_inputs, the loading half of shader_program_with_quad_mask: from the code
// store when the program let its code go, from the program while it still has it, failure when both
// are gone. No programs are initialized: the store is opened directly on a scratch root.
static void test_quad_mask_reload() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], open_root[MAX_PATH], code_dir[MAX_PATH], entry[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    // A scratch root created by this run alone (pid, tick and attempt): never a directory an earlier
    // run or another process owns. Abort without touching anything else if it can't be made.
    bool created = false;
    for (int attempt = 0; attempt != 8 && !created; attempt++) {
        _snwprintf(root, MAX_PATH, L"%ssludgemu_quad_test_%lu_%llu_%d", temp, GetCurrentProcessId(),
                   (unsigned long long)GetTickCount64(), attempt);
        created = CreateDirectoryW(root, nullptr) != 0;
    }
    CHECK(created);
    if (!created)
        return;
    _snwprintf(open_root, MAX_PATH, L"%s\\", root);
    _snwprintf(code_dir, MAX_PATH, L"%s\\code", root);
    const u64 key = 0x5151515151515152ull;
    _snwprintf(entry, MAX_PATH, L"%s\\%016llx.%016llx.code", code_dir, (unsigned long long)key, code_store_tag());

    ShaderInfo info = {};
    info.stage = SHADER_PIXEL;
    u8 code[256];
    for (usize i = 0; i != sizeof(code); i++)
        code[i] = (u8)(i * 5 + 3);

    // The store opens (and creates) its folder under the scratch root; keep the entry to reload.
    if (!code_store_open(open_root, 30)) {
        CHECK(false);
        RemoveDirectoryW(code_dir);
        RemoveDirectoryW(root);
        return;
    }
    CHECK(code_store_put(key, code, sizeof(code), info) == CODE_PUT_WRITTEN);

    u8* got_code = nullptr;
    u32 got_size = 0;
    ShaderInfo got_info = {};
    // Released program: code and info are gone, its key is what remains; one store read brings both
    // back with the mask set on the copy.
    ShaderProgram* gone = make_program(key, sizeof(code));
    CHECK(shader_program_quad_mask_inputs(gone, &got_code, &got_size, &got_info));
    CHECK(got_code && got_size == sizeof(code) && memcmp(got_code, code, sizeof(code)) == 0);
    CHECK(got_info.ps_quad_mask == 1 && got_info.stage == SHADER_PIXEL);
    free(got_code);
    got_code = nullptr;
    free(gone);
    // Still-held program: its in-memory code and info win, the store is not read.
    ShaderProgram* held = make_program(0x5151515151515153ull, sizeof(code));
    held->code = (u8*)malloc(sizeof(code));
    held->info = (ShaderInfo*)malloc(sizeof(ShaderInfo));
    if (held->code)
        memcpy(held->code, code, sizeof(code));
    if (held->info)
        *held->info = info;
    CHECK(held->code && held->info);
    CHECK(shader_program_quad_mask_inputs(held, &got_code, &got_size, &got_info));
    CHECK(got_code && got_code != held->code && got_size == sizeof(code) &&
          memcmp(got_code, code, sizeof(code)) == 0 && got_info.ps_quad_mask == 1);
    free(got_code);
    free(held->code);
    free(held->info);
    free(held);
    // Neither place has it: false, outputs cleared.
    ShaderProgram* missing = make_program(0x5151515151515154ull, sizeof(code));
    got_code = code;
    got_size = 7;
    CHECK(!shader_program_quad_mask_inputs(missing, &got_code, &got_size, &got_info));
    CHECK(got_code == nullptr && got_size == 0);
    free(missing);

    // Explicit cleanup of exactly what this test created.
    code_store_close();
    DeleteFileW(entry);
    RemoveDirectoryW(code_dir);
    RemoveDirectoryW(root);
}

static void put_u32(u8* at, u32 v) {
    memcpy(at, &v, 4);
}

static void put_u64(u8* at, u64 v) {
    memcpy(at, &v, 8);
}

static u8* wrap_object(const u8* object, usize decompressed, bool corrupt, usize* out_size);

// A minimal console container for SHADER_COMPUTE: a DXBC whose DXIL part carries an XBCH object of
// `decompressed` bytes (header, the compute record and its thread group, filler, and a seed-pattern
// code at the very end). `corrupt` flips bytes inside the zlib stream. Malloc'ed; *out_size set.
static u8* make_container(usize decompressed, u32 seed, bool corrupt, usize* out_size) {
    const u32 code_size = 64;
    const usize payload = decompressed - 0x10;
    const u64 code_at = payload - code_size;
    u8* object = (u8*)malloc(decompressed);
    if (!object)
        return nullptr;
    for (usize i = 0; i != decompressed; i++)
        object[i] = (u8)(i * 3 + seed);
    put_u32(object, 0x4D535346u); // "FSSM"
    put_u32(object + 4, 0x101);
    put_u64(object + 8, payload);
    u8* payload_at = object + 0x10;
    put_u64(payload_at + 0x60, 0x68); // compute record offset in the payload
    u8* record = payload_at + 0x68;
    put_u64(record, code_at);
    put_u64(record + 8, code_size);
    put_u32(record + 0x14, 0); // flags: wave64
    put_u64(record + 0x38, 0); // neither layout nor used-resource records
    put_u32(record + 0x44, 0); // float mode
    put_u32(record + 0x4C, 0); // LDS bytes
    put_u32(record + 0x50, 0); // VGPRs used: none recorded
    u8* data = record + 0x54;
    put_u32(data + 0x24, 32); // compute RSRC2 doubled: user_sgprs comes out as 16
    put_u32(data + 0x28, 8);
    put_u32(data + 0x2C, 4);
    put_u32(data + 0x30, 2);
    for (u32 i = 0; i != code_size; i++)
        payload_at[code_at + i] = (u8)(i * 7 + seed);
    u8* box = wrap_object(object, decompressed, corrupt, out_size);
    free(object);
    return box;
}

// Wraps a decompressed FSSM object in a DXBC DXIL part's XBCH block: a zlib stream of stored
// (uncompressed) blocks (the app builds libdeflate decompress-only, so the fixture carries its own
// bytes instead of asking it to compress), then the DXBC header and the DXIL part.
static u8* wrap_object(const u8* object, usize decompressed, bool corrupt, usize* out_size) {
    usize bound = decompressed + (decompressed / 65535 + 1) * 5 + 6;
    u8* packed = (u8*)malloc(bound);
    usize packed_size = 0;
    if (packed) {
        packed[packed_size++] = 0x78;
        packed[packed_size++] = 0x01;
        usize at = 0;
        for (;;) {
            usize chunk = decompressed - at;
            if (chunk > 65535)
                chunk = 65535;
            bool last = at + chunk == decompressed;
            u16 len = (u16)chunk;
            u16 nlen = (u16)~len;
            packed[packed_size++] = last ? 1 : 0;
            memcpy(packed + packed_size, &len, 2);
            packed_size += 2;
            memcpy(packed + packed_size, &nlen, 2);
            packed_size += 2;
            memcpy(packed + packed_size, object + at, chunk);
            packed_size += chunk;
            at += chunk;
            if (last)
                break;
        }
        u32 adler_a = 1, adler_b = 0;
        for (usize i = 0; i != decompressed; i++) {
            adler_a = (adler_a + object[i]) % 65521;
            adler_b = (adler_b + adler_a) % 65521;
        }
        u32 adler = adler_b * 65536 + adler_a;
        packed[packed_size++] = (u8)(adler >> 24);
        packed[packed_size++] = (u8)(adler >> 16);
        packed[packed_size++] = (u8)(adler >> 8);
        packed[packed_size++] = (u8)adler;
    }
    if (!packed_size) {
        free(packed);
        return nullptr;
    }
    const usize dxil_size = 36 + 24 + packed_size;
    const usize total = 36 + 8 + dxil_size;
    u8* container = (u8*)calloc(1, total);
    if (!container) {
        free(packed);
        return nullptr;
    }
    put_u32(container, 0x43425844u); // "DXBC"
    put_u32(container + 28, 1);
    put_u32(container + 32, 36); // the one part's offset
    put_u32(container + 36, 0x4C495844u); // "DXIL"
    put_u32(container + 40, (u32)dxil_size);
    put_u32(container + 44 + 24, 0x54414458u); // "XDAT", a header Xbox One containers have too
    u8* dxil = container + 44 + 36;
    put_u32(dxil, 0x48434258u); // "XBCH"
    put_u32(dxil + 4, 1);
    put_u32(dxil + 8, (u32)packed_size);
    put_u32(dxil + 16, (u32)decompressed);
    memcpy(dxil + 24, packed, packed_size);
    free(packed);
    if (corrupt)
        dxil[24 + packed_size - 1] ^= 0xFF; // the stream's last byte is its Adler-32 checksum
    *out_size = total;
    return container;
}

// An FSSM compute object with a root layout table of `layout_count` entries at payload offset
// `layout_at` and a used-resource table of `used_count` entries at `used_at`, wrapped in a container.
// Entries are filled with a pattern where a table fits the payload, so callers test bounds with
// offsets outside it. Malloc'ed; *out_size set.
static u8* make_native_container(u32 layout_count, u64 layout_at, u32 used_count, u64 used_at,
                                 usize* out_size) {
    const usize payload = 0x240;
    const usize decompressed = 0x10 + payload;
    u8* object = (u8*)calloc(1, decompressed);
    if (!object)
        return nullptr;
    put_u32(object, 0x4D535346u); // "FSSM"
    put_u32(object + 4, 0x101);
    put_u64(object + 8, payload);
    u8* p = object + 0x10;
    put_u64(p + 0x60, 0x68); // compute record offset in the payload
    u8* record = p + 0x68;
    put_u64(record, 0x140); // code offset in the payload
    put_u64(record + 8, 0x40); // code size
    put_u64(record + 0x28, layout_at);
    put_u64(record + 0x30, used_at);
    put_u32(record + 0x38, layout_count);
    put_u32(record + 0x3C, used_count);
    put_u32(record + 0x50, 4); // VGPRs used
    u8* data = record + 0x54;
    put_u32(data + 0x24, 16 << 1);
    put_u32(data + 0x28, 8);
    put_u32(data + 0x2C, 4);
    put_u32(data + 0x30, 2);
    for (u32 i = 0; i != 0x40; i++)
        p[0x140 + i] = (u8)i;
    if (layout_count && layout_at + 20ull * layout_count <= payload)
        for (u32 i = 0; i != layout_count * 20; i++)
            p[layout_at + i] = (u8)(0x40 + i);
    if (used_count && used_at + 20ull * used_count <= payload)
        for (u32 i = 0; i != used_count * 20; i++)
            p[used_at + i] = (u8)(0x80 + i);
    u8* box = wrap_object(object, decompressed, false, out_size);
    free(object);
    return box;
}

// FSSM root layout and used-resource tables: entries of 20 bytes at payload offsets in the record
// (+0x28, +0x30), counts at +0x38 and +0x3c, borrowed from the object; empty tables have no pointer
// and don't read their offset; a table reaching past the payload refuses the container.
static void test_native_tables() {
    const char* error = nullptr;
    ConsoleContainerShader shader = {};
    usize size = 0;

    // Two layout entries at 0x1C0 and three used entries ending exactly at the payload's end.
    u8* box = make_native_container(2, 0x1C0, 3, 0x240 - 60, &size);
    CHECK(box != nullptr);
    if (box) {
        CHECK(console_container_open(box, size, SHADER_COMPUTE, &shader, &error));
        CHECK(shader.native_layout_count == 2 && shader.native_used_count == 3);
        CHECK(shader.native_layout == shader.object + 0x10 + 0x1C0);
        CHECK(shader.native_used == shader.object + 0x10 + (0x240 - 60));
        if (shader.native_layout && shader.native_used) {
            CHECK(shader.native_layout[0] == 0x40 && shader.native_layout[39] == (u8)(0x40 + 39));
            CHECK(shader.native_used[0] == 0x80 && shader.native_used[59] == (u8)(0x80 + 59));
        }
        console_container_close(&shader);
        free(box);
    }

    // Counts zero: offsets aren't read, so empty tables at absent or wild offsets open with no spans.
    box = make_native_container(0, 0xDEADBEEFDEADBEEFull, 0, 0x240 + 64, &size);
    CHECK(box != nullptr);
    if (box) {
        CHECK(console_container_open(box, size, SHADER_COMPUTE, &shader, &error));
        CHECK(shader.native_layout_count == 0 && shader.native_used_count == 0);
        CHECK(shader.native_layout == nullptr && shader.native_used == nullptr);
        console_container_close(&shader);
        free(box);
    }

    // A table reaching past the payload, by one byte, or by wrapping: refused.
    struct Case {
        u32 layout_count;
        u64 layout_at;
        u32 used_count;
        u64 used_at;
    };
    const Case bad[] = {
        {1, 0x240, 0, 0},                  // starts at the payload's end
        {1, 0x240 - 19, 0, 0},             // one byte past the end
        {2, 0x240 - 20, 0, 0},             // second entry past the end
        {0, 0, 1, 0x240},                  // used table at the payload's end
        {0, 0, 1, ~0ull - 8},              // used table offset wrapping around 64 bits
        {0, 0, 0xFFFFFFFFu, 0x100},        // count whose byte size overflows the payload
        {1, 0x240 - 20, 1, 0x240 - 19},    // layout fits, used doesn't
    };
    for (const Case& c : bad) {
        box = make_native_container(c.layout_count, c.layout_at, c.used_count, c.used_at, &size);
        CHECK(box != nullptr);
        if (!box)
            continue;
        error = nullptr;
        CHECK(!console_container_open(box, size, SHADER_COMPUTE, &shader, &error));
        CHECK(error != nullptr && shader.object == nullptr);
        free(box);
    }
}

// More successful opens held at once than the pool has slots (8): overflow opens allocate directly
// and must not disturb the held ones; a corrupt container refuses; after every held open is closed
// the pooled buffers and decompressors serve again. One thread, held simultaneously by construction.
static void test_container_pool() {
    usize small_size = 0, large_size = 0, bad_size = 0;
    u8* small_box = make_container(KiB(1), 1, false, &small_size);
    u8* large = make_container(KiB(600), 2, false, &large_size); // over the 512 KiB pooled cap
    u8* bad = make_container(KiB(1), 3, true, &bad_size);
    CHECK(small_box != nullptr && large != nullptr && bad != nullptr);
    if (!small_box || !large || !bad) {
        free(small_box);
        free(large);
        free(bad);
        return;
    }

    // Nine opens of the small_box container held together (past the 8 pooled slots), plus the large
    // one: ten successful opens in flight, each with its own storage.
    enum { HELD = 9 };
    ConsoleContainerShader held[HELD];
    ConsoleContainerShader big = {};
    const char* error = nullptr;
    bool opened_all = true;
    for (int i = 0; i != HELD; i++)
        if (!console_container_open(small_box, small_size, SHADER_COMPUTE, &held[i], &error))
            opened_all = false;
    if (!console_container_open(large, large_size, SHADER_COMPUTE, &big, &error))
        opened_all = false;
    CHECK(opened_all);
    // Independent contents: every held open reads back its own seed's code and thread group.
    for (int i = 0; i != HELD; i++) {
        bool ok = held[i].code_size == 64 && held[i].user_sgprs == 16 && held[i].threads[0] == 8 &&
                  held[i].threads[1] == 4 && held[i].threads[2] == 2;
        if (ok)
            for (u32 j = 0; j != held[i].code_size; j++)
                if (held[i].code[j] != (u8)(j * 7 + 1))
                    ok = false;
        CHECK(ok);
        CHECK(held[i].object != nullptr && held[i].object != big.object);
        for (int j = i + 1; j != HELD; j++)
            CHECK(held[i].object != held[j].object);
    }
    bool big_ok = big.code_size == 64 && big.user_sgprs == 16 && big.threads[0] == 8 && big.threads[1] == 4 &&
                  big.threads[2] == 2;
    if (big_ok)
        for (u32 j = 0; j != big.code_size; j++)
            if (big.code[j] != (u8)(j * 7 + 2))
                big_ok = false;
    CHECK(big_ok);
    // A corrupt container refuses even while the pool is exhausted.
    ConsoleContainerShader shader;
    error = nullptr;
    CHECK(!console_container_open(bad, bad_size, SHADER_COMPUTE, &shader, &error) && error != nullptr);
    // Pool growth: release all but the first small_box hold, then open a medium (200 KiB) container
    // while it is still held: the pooled slot it lands in must grow past its small_box buffer without
    // disturbing the held bytes, on the open and on the close back into the pool.
    usize medium_size = 0;
    u8* medium = make_container(KiB(200), 4, false, &medium_size);
    CHECK(medium != nullptr);
    const u8* held_object = held[0].object;
    for (int i = 1; i != HELD; i++)
        console_container_close(&held[i]);
    ConsoleContainerShader grown = {};
    bool grown_open = false;
    if (medium)
        grown_open = console_container_open(medium, medium_size, SHADER_COMPUTE, &grown, &error);
    CHECK(grown_open);
    if (grown_open) {
        bool ok = grown.code_size == 64 && grown.user_sgprs == 16 && grown.threads[0] == 8 &&
                  grown.threads[1] == 4 && grown.threads[2] == 2;
        if (ok)
            for (u32 j = 0; j != grown.code_size; j++)
                if (grown.code[j] != (u8)(j * 7 + 4))
                    ok = false;
        CHECK(ok);
        CHECK(grown.object != held_object);
        bool still = held[0].object == held_object && held[0].code_size == 64;
        if (still)
            for (u32 j = 0; j != held[0].code_size; j++)
                if (held[0].code[j] != (u8)(j * 7 + 1))
                    still = false;
        CHECK(still);
        console_container_close(&grown);
        still = held[0].object == held_object && held[0].code_size == 64;
        if (still)
            for (u32 j = 0; j != held[0].code_size; j++)
                if (held[0].code[j] != (u8)(j * 7 + 1))
                    still = false;
        CHECK(still);
    }
    free(medium);
    // Release everything, then reuse: pooled slots and decompressors serve a fresh open exactly.
    for (int i = 0; i != HELD; i++)
        console_container_close(&held[i]);
    console_container_close(&big);
    CHECK(console_container_open(small_box, small_size, SHADER_COMPUTE, &shader, &error));
    CHECK(shader.code_size == 64 && shader.code && shader.code[0] == (u8)1 &&
          shader.code[63] == (u8)(63 * 7 + 1));
    console_container_close(&shader);
    free(small_box);
    free(large);
    free(bad);
}

// An Xbox One container: a compute program's object (4 bytes of code at 0x268, its resource list there after)
// that reads a 3D texture t2 through slot 5 of root parameter 1's table.
static void test_xbox_one_container() {
    enum : u32 { CODE = 0x268, USES = 0x26C, OBJECT = 0x290 };
    u8 object[OBJECT] = {};
    put_u32(object + 0x20, 6); // the compute stage
    put_u32(object + 0x28, CODE - 0x28);
    put_u32(object + 0x1DC, 4);
    put_u32(object + 0x200, 1);
    put_u32(object + 0x208, USES - 0x28);
    put_u32(object + 0x210, 5);
    put_u32(object + 0x250, 16 << 1);
    for (u32 i = 0; i < 3; i++)
        put_u32(object + 0x258 + i * 4, 8 >> i);
    put_u32(object + CODE, 0xbf810000);
    put_u32(object + USES, 2 << 8);
    put_u32(object + USES + 4, 8 << 8 | 1);
    put_u32(object + USES + 8, 5 * 8);

    u8 box[1024] = {};
    put_u32(box, 0x43425844u); // "DXBC"
    put_u32(box + 24, sizeof(box));
    put_u32(box + 28, 2);
    put_u32(box + 32, 40);
    put_u32(box + 36, 104);
    put_u32(box + 40, 0x30565350u); // "PSV0", with the texture's kind
    put_u32(box + 44, 56);
    u8* psv = box + 48;
    put_u32(psv, 24);
    put_u32(psv + 28, 1);
    put_u32(psv + 32, 20);
    put_u32(psv + 36, 3); // a typed SRV: space 0, t2, a 3D texture
    put_u32(psv + 44, 2);
    put_u32(psv + 48, 2);
    put_u32(psv + 52, 4);
    put_u32(box + 104, 0x4C495844u); // "DXIL"
    u8* dxil = box + 112;
    put_u32(box + 108, sizeof(box) - 112);
    put_u32(dxil + 24, 0x54414458u); // "XDAT": one section
    put_u32(dxil + 28, 1);
    put_u32(dxil + 32, 36);
    put_u32(dxil + 40, 48);
    put_u32(dxil + 52, OBJECT << 8);
    // A zlib stream of one stored block.
    u8* packed = dxil + 56;
    u32 adler_a = 1, adler_b = 0;
    for (u8 byte : object) {
        adler_a = (adler_a + byte) % 65521;
        adler_b = (adler_b + adler_a) % 65521;
    }
    put_u32(packed, 0x00010178 | OBJECT << 24);
    put_u32(packed + 3, OBJECT | ~OBJECT << 16);
    memcpy(packed + 7, object, OBJECT);
    put_u32(packed + 7 + OBJECT, _byteswap_ulong(adler_b << 16 | adler_a));
    put_u32(dxil + 44, 8 + 7 + OBJECT + 4);

    ConsoleContainerShader shader;
    const char* error = nullptr;
    CHECK(console_container_open(box, sizeof(box), SHADER_COMPUTE, &shader, &error));
    CHECK(shader.gfx7 && shader.user_sgprs == 16 && shader.vgpr_count == 8);
    CHECK(shader.threads[0] == 8 && shader.threads[1] == 4 && shader.threads[2] == 2);
    CHECK(shader.gfx7_images == 1 && shader.code_size == 4 + sizeof(Gfx7Image));
    Gfx7Image image;
    memcpy(&image, shader.code + 4, sizeof(image));
    CHECK(image.parameter == 1 && image.dim == DIM_3D && image.index == 5);
    // Not an FSSM object: no native root layout or used-resource spans.
    CHECK(shader.native_layout_count == 0 && shader.native_used_count == 0);
    CHECK(shader.native_layout == nullptr && shader.native_used == nullptr);
    console_container_close(&shader);
    // It has no pixel program, and an image without a known kind can't be translated.
    CHECK(!console_container_open(box, sizeof(box), SHADER_PIXEL, &shader, &error));
    put_u32(psv + 44, 3);
    CHECK(!console_container_open(box, sizeof(box), SHADER_COMPUTE, &shader, &error));
}

void test_shader_dxil_shrink() {
    test_xbox_one_container();
    test_native_tables();
    // Regression guards: cold ShaderInfo / PipelineFixedState / PipelineVariant storage must stay
    // outlined so tens of thousands of live programs and pipelines do not pin hundreds of MiB.
    CHECK(sizeof(ShaderProgram) <= 2048);
    CHECK(sizeof(ConsolePipelineState) <= 512);

    // A sole-owned heap payload (never interned): freed exactly once on the dedicated DXIL heap.
    {
        ShaderProgram* p = make_program(0xB1, 64);
        p->binary.dxil = shader_binary_alloc(64);
        p->binary.dxil_owner = p->binary.dxil;
        memset(p->binary.dxil, 0x5A, 64);
        p->binary.dxil_size = 64;
        bool had = false;
        CHECK(shader_program_release_dxil(p, &had) == 64 && had && p->binary.dxil == nullptr);
        bool had2 = true;
        CHECK(shader_program_release_dxil(p, &had2) == 0 && !had2);
        shader_binary_heap_compact();
        free(p);
    }

    // Cache-backed reloads: records load as owned copies (interned on first use), including
    // after a close/reopen against the pack on disk.
    wchar_t temp[MAX_PATH], root[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_shrink_test_%lu", temp, GetCurrentProcessId());
    const u64 gen = 0x5151515151515151ull;
    ShaderBinary stored;
    memset(&stored, 0, sizeof(stored));
    stored.dxil_size = 1000;
    stored.dxil = malloc(stored.dxil_size);
    for (usize i = 0; i < stored.dxil_size; i++)
        ((u8*)stored.dxil)[i] = (u8)(i * 7 + 9);

    CHECK(shader_cache_open(root, gen));
    CHECK(shader_cache_store(0xC1, 128, stored));
    {
        // Two programs reloading the same owned copy join one interned payload.
        ShaderProgram* a = make_program(0xC1, 128);
        ShaderProgram* b = make_program(0xC1, 128);
        const ShaderBinary* ba = shader_program_binary_lock(a);
        CHECK(ba && matches(*ba, (const u8*)stored.dxil, stored.dxil_size) && a->dxil_interned);
        shader_program_binary_unlock(a);
        const ShaderBinary* bb = shader_program_binary_lock(b);
        CHECK(bb && b->dxil_interned && b->binary.dxil == a->binary.dxil);
        shader_program_binary_unlock(b);
        bool had = false;
        CHECK(shader_program_release_dxil(a, &had) == 0 && had); // joiner release: payload lives on
        CHECK(matches(b->binary, (const u8*)stored.dxil, stored.dxil_size));
        CHECK(shader_program_release_dxil(b, &had) == stored.dxil_size && had);
        // Reload after the payload was freed: from the cache again, bytes intact.
        ba = shader_program_binary_lock(a);
        CHECK(ba && matches(*ba, (const u8*)stored.dxil, stored.dxil_size));
        shader_program_binary_unlock(a);
        CHECK(shader_program_release_dxil(a, nullptr) == stored.dxil_size);
        free(a);
        free(b);
    }
    shader_cache_close();
    CHECK(shader_cache_open(root, gen)); // same record reloads from the pack on disk, owned + interned
    {
        ShaderProgram* p = make_program(0xC1, 128);
        const ShaderBinary* bp = shader_program_binary_lock(p);
        CHECK(bp && p->dxil_interned && matches(*bp, (const u8*)stored.dxil, stored.dxil_size));
        shader_program_binary_unlock(p);
        bool had = false;
        CHECK(shader_program_release_dxil(p, &had) == stored.dxil_size && had && p->binary.dxil == nullptr);
        bp = shader_program_binary_lock(p); // shrink then reload: owned copy again, bytes intact
        CHECK(bp && matches(*bp, (const u8*)stored.dxil, stored.dxil_size));
        shader_program_binary_unlock(p);
        CHECK(shader_program_release_dxil(p, nullptr) == stored.dxil_size);
        free(p);
    }
    shader_cache_close();
    free(stored.dxil);
    wchar_t pack[MAX_PATH];
    _snwprintf(pack, MAX_PATH, L"%s\\programs.pack", root);
    DeleteFileW(pack);
    RemoveDirectoryW(root);

    test_quad_mask_reload();
    test_container_pool();
}
