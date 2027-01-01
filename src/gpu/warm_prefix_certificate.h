#pragma once

#include <string.h>
#include "common/types.h"

// A warm-up hint may reuse a previously checked prefix only for the same file, in the same
// driver store, with the same metadata. This is never a certificate for handing a blob to the
// driver: pipeline_store's full header, digest and payload checksum still apply there.
struct WarmPrefixStamp {
    u64 volume, id_lo, id_hi;
    u64 bytes, created, written, changed;
};

inline bool warm_prefix_stamp_valid(const WarmPrefixStamp& s) {
    // Unsupported file-identity/change-time queries cannot supply a certificate.
    return s.volume && (s.id_lo || s.id_hi) && s.bytes && s.created && s.written && s.changed;
}

inline bool warm_prefix_stamp_matches(const WarmPrefixStamp& a, const WarmPrefixStamp& b) {
    return warm_prefix_stamp_valid(a) && warm_prefix_stamp_valid(b) &&
           a.volume == b.volume && a.id_lo == b.id_lo && a.id_hi == b.id_hi &&
           a.bytes == b.bytes && a.created == b.created && a.written == b.written && a.changed == b.changed;
}

constexpr u32 WARM_PREFIX_PARTS = 7; // checked against PIPELINE_DIGEST_PARTS at the use site
struct WarmPrefixRecord {
    u64 key;
    WarmPrefixStamp stamp;
    u64 parts[WARM_PREFIX_PARTS];
    u64 check;
};
static_assert(sizeof(WarmPrefixStamp) == 56 && sizeof(WarmPrefixRecord) == 128);

inline u64 warm_prefix_checksum(const WarmPrefixRecord& r, u64 driver) {
    u64 h = 0xcbf29ce484222325ull ^ driver;
    const u8* p = (const u8*)&r;
    for (usize i = 0; i < offsetof(WarmPrefixRecord, check); ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

inline bool warm_prefix_record_matches(const WarmPrefixRecord& r, u64 driver, u64 key,
                                       const WarmPrefixStamp& current) {
    return key && r.key == key && r.check == warm_prefix_checksum(r, driver) &&
           warm_prefix_stamp_matches(r.stamp, current);
}
