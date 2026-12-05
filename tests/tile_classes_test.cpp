// Tests for shared tiles by description class (gpu/tile_classes): classes, holders and owners.

#include <string.h>

#include "gpu/shared_tiles.h"
#include "gpu/tile_classes.h"
#include "test.h"

static D3D12_RESOURCE_DESC1 target_desc(DXGI_FORMAT format, u64 width, u32 height) {
    D3D12_RESOURCE_DESC1 d;
    memset(&d, 0, sizeof(d));
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = width;
    d.Height = height;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    return d;
}

// Equal descriptions are one class; any difference in what lays out or compresses texels is another.
// Flags that don't matter don't split classes.
static void test_classes() {
    D3D12_RESOURCE_DESC1 a = target_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 2560, 1440);
    D3D12_RESOURCE_DESC1 b = a;
    u64 ca = target_texture_class(a, 1, 0x10000);
    CHECK(ca != 0);
    CHECK(target_texture_class(b, 1, 0x10000) == ca);
    b.Alignment = 65536; // not part of the class
    b.Flags = (D3D12_RESOURCE_FLAGS)(b.Flags | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
    CHECK(target_texture_class(b, 1, 0x10000) == ca);

    b = a;
    b.Format = DXGI_FORMAT_R32_UINT; // same bytes per texel, other format
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    b = a;
    b.Width = 1280;
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    b = a;
    b.Height = 720;
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    b = a;
    b.DepthOrArraySize = 2;
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    b = a;
    b.SampleDesc.Count = 4;
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    b = a;
    b.Flags = (D3D12_RESOURCE_FLAGS)(b.Flags | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    CHECK(target_texture_class(b, 1, 0x10000) != ca);
    CHECK(target_texture_class(a, 2, 0x10000) != ca); // mips
    CHECK(target_texture_class(a, 1, 0x20000) != ca); // the same description from another place
}

// Holders count per class: a key is shared with another class while one of its textures holds it.
static void test_holders() {
    TileClassMap m = {};
    const u64 key = SHARED_TILE_FRAME | 5, x = 0x100, y = 0x200;
    CHECK(!tile_held_by_other(&m, key, x));
    CHECK(tile_holder_add(&m, key, x));
    CHECK(tile_holder_add(&m, key, x));
    CHECK(!tile_held_by_other(&m, key, x)); // two textures of one class
    CHECK(tile_held_by_other(&m, key, y));
    CHECK(tile_holder_add(&m, key, y));
    CHECK(tile_held_by_other(&m, key, x));
    CHECK(tile_held_by_other(&m, key, y));
    tile_holder_remove(&m, key, y);
    CHECK(!tile_held_by_other(&m, key, x));
    tile_holder_remove(&m, key, x);
    tile_holder_remove(&m, key, x);
    CHECK(!tile_held_by_other(&m, key, y));
    CHECK(m.live == 0);
    tile_holder_remove(&m, key, x); // unknown holds release nothing
    CHECK(m.live == 0);
    // Many keys and classes: the map grows and stays right.
    for (u32 i = 0; i < 5000; i++) {
        CHECK(tile_holder_add(&m, SHARED_TILE_FRAME | i, x));
        if (i % 3 == 0)
            CHECK(tile_holder_add(&m, SHARED_TILE_FRAME | i, y));
    }
    for (u32 i = 0; i < 5000; i++)
        CHECK(tile_held_by_other(&m, SHARED_TILE_FRAME | i, x) == (i % 3 == 0));
    tile_class_map_free(&m);
}

// The owner decides activation: a texture writing tiles another class wrote last takes them over; tiles
// its own class wrote last, or nobody (fresh ones), keep their contents.
static void test_owners() {
    TileClassMap m = {};
    const u64 x = 0x100, y = 0x200;
    const u64 keys[3] = {SHARED_TILE_FRAME | 1, SHARED_TILE_FRAME | 2, SHARED_TILE_PRIVATE};
    CHECK(!tile_owned_by_other(&m, keys, 3, x)); // nobody wrote them
    tile_owner_set(&m, keys[0], x);
    tile_owner_set(&m, keys[1], x);
    CHECK(!tile_owned_by_other(&m, keys, 3, x)); // its own class: contents kept
    CHECK(tile_owned_by_other(&m, keys, 3, y));  // another class's: activated
    // y writes one of them: x writing both now takes that one over.
    tile_owner_set(&m, keys[1], y);
    CHECK(tile_owned_by_other(&m, keys, 3, x));
    CHECK(!tile_owned_by_other(&m, keys, 1, x));
    CHECK(tile_owner(&m, keys[1]) == y);
    // A tile back in the pool is nobody's.
    tile_owner_clear(&m, keys[1]);
    CHECK(tile_owner(&m, keys[1]) == 0);
    CHECK(!tile_owned_by_other(&m, keys, 3, x));
    CHECK(tile_owner(&m, SHARED_TILE_PRIVATE) == 0);
    tile_class_map_free(&m);
}

void test_tile_classes() {
    test_classes();
    test_holders();
    test_owners();
}
