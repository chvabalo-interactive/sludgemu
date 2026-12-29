#pragma once

#include <cstring>
#include <span>

#include "common/types.h"

// Inspect only a bounded WAV prefix; the actual PCM sample payload is never
// loaded by the overlay. A supported complete RIFF/PCM header establishes the
// cue duration before handing the path to the existing WinMM async player.
namespace achievement_banner {
inline double pcm_wave_duration(std::span<const u8> prefix, u64 file_size) {
    auto has = [&](usize x, usize count) {
        return x <= prefix.size() && count <= prefix.size() - x;
    };
    auto tag = [&](usize x, const char* text) {
        return has(x, 4) && std::memcmp(prefix.data() + x, text, 4) == 0;
    };
    auto word = [&](usize x) -> u16 {
        return (u16)((u16)prefix[x] | (u16)prefix[x + 1] << 8);
    };
    auto dword = [&](usize x) -> u32 {
        return (u32)prefix[x] | (u32)prefix[x + 1] << 8 |
               (u32)prefix[x + 2] << 16 | (u32)prefix[x + 3] << 24;
    };
    if (!has(0, 12) || !tag(0, "RIFF") || !tag(8, "WAVE"))
        return 0;
    const u64 container_size = (u64)dword(4) + 8;
    if (container_size < 12 || container_size > file_size)
        return 0;
    u32 byte_rate = 0, block_align = 0;
    for (usize p = 12; has(p, 8) && (u64)p + 8 <= container_size;) {
        const u32 size = dword(p + 4);
        const u64 body = (u64)p + 8;
        if ((u64)size > container_size - body)
            return 0;
        if (tag(p, "fmt ")) {
            if (size < 16 || !has(p + 8, 16) || word(p + 8) != 1)
                return 0; // Not ordinary uncompressed PCM.
            const u32 channels = word(p + 10), rate = dword(p + 12), bits = word(p + 22);
            byte_rate = dword(p + 16);
            block_align = word(p + 20);
            if (!channels || channels > 8 || !rate || rate > 384000 ||
                !bits || bits > 32 || bits % 8 || block_align != channels * bits / 8 ||
                byte_rate != rate * block_align)
                return 0;
        } else if (tag(p, "data")) {
            if (!byte_rate || !block_align || !size || size % block_align)
                return 0;
            return (double)size / byte_rate;
        }
        const u64 next = body + size + (size & 1);
        if (next > prefix.size() || next > container_size)
            return 0;
        p = (usize)next;
    }
    return 0;
}
} // namespace achievement_banner
