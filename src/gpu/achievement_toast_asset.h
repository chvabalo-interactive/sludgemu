#pragma once

#include <algorithm>
#include <span>

#include "common/types.h"

// An optional private preview image, packed offline as short runs or literals.
// The normal open-source build has no payload. Alpha masks expand to white RGBA;
// RGB expands to opaque RGBA. Decode directly into the already-reserved atlas.
namespace achievement_banner {
struct PackedImage {
    u32 width, height, channels;
    std::span<const u8> data;
};

inline bool unpack_image(const PackedImage& image, u8* dst, usize pitch) {
    if (!dst || !image.width || !image.height || image.width > 4096 || image.height > 4096 ||
        (image.channels != 1 && image.channels != 3) || pitch < (usize)image.width * 4)
        return false;
    const usize total = (usize)image.width * image.height;
    usize in = 0, out = 0;
    while (in < image.data.size() && out < total) {
        const u32 control = image.data[in++];
        const usize count = (control & 0x7f) + 1;
        const bool repeat = (control & 0x80) != 0;
        const usize bytes = (repeat ? 1 : count) * image.channels;
        if (count > total - out || bytes > image.data.size() - in)
            return false;
        for (usize i = 0; i < count; ++i, ++out) {
            const u8* value = image.data.data() + in + (repeat ? 0 : i * image.channels);
            u8* pixel = dst + (out / image.width) * pitch + (out % image.width) * 4;
            if (image.channels == 1) {
                pixel[0] = pixel[1] = pixel[2] = 255;
                pixel[3] = value[0];
            } else {
                pixel[0] = value[0];
                pixel[1] = value[1];
                pixel[2] = value[2];
                pixel[3] = 255;
            }
        }
        in += bytes;
    }
    return out == total && in == image.data.size();
}

// Reference sprite timing: 147 frames over 7.4 seconds, starting at t=2.0.
// Bound the last frame instead of wrapping as the toast closes.
constexpr u32 rare_frame_count = 147;
inline u32 rare_frame(double elapsed) {
    if (!(elapsed > 2.0))
        return 0;
    if (elapsed >= 9.4)
        return rare_frame_count - 1;
    return std::min(rare_frame_count - 1, (u32)((elapsed - 2.0) * rare_frame_count / 7.4));
}

constexpr u32 sprite_frame_size = 75;
constexpr u32 sprite_stride = sprite_frame_size + 2;
constexpr u32 sprite_columns = 12;
constexpr u32 sprite_rows = (rare_frame_count + sprite_columns - 1) / sprite_columns;

struct SpriteOffset { u32 x, y; };
inline SpriteOffset rare_frame_offset(double elapsed) {
    const u32 index = rare_frame(elapsed);
    return {(index % sprite_columns) * sprite_stride + 1, (index / sprite_columns) * sprite_stride + 1};
}
} // namespace achievement_banner
