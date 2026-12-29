#pragma once

#include <algorithm>
#include <cmath>

#include "common/types.h"

// The presenter owns the clock. It advances only once per rendered frame while
// a notification is active, and never starts another animation until the
// current one is finished. No timer threads, frame-count-dependent animation,
// or idle notification polling beyond the existing atomic queue flag.
namespace achievement_banner {
constexpr double duration = 10.5;
constexpr float logical_height = 75.f;
constexpr float logical_width = 355.f;
constexpr float logical_margin = 40.f;

inline float smooth(double t, double begin, double end) {
    float x = (float)std::clamp((t - begin) / (end - begin), 0.0, 1.0);
    return x * x * (3.f - 2.f * x);
}

struct Motion {
    float opacity, scale, expansion, logo, emblem, text, text_offset, pulse;
};

inline Motion motion(double t) {
    if (t < 0.1 || t >= duration)
        return {};
    Motion m{};
    m.opacity = smooth(t, .10, .25) * (1.f - smooth(t, 10.08, 10.43));
    if (t < .42)
        m.scale = .10f + smooth(t, .10, .42);
    else if (t < .55)
        m.scale = 1.10f - .10f * smooth(t, .42, .55);
    else if (t < 9.98)
        m.scale = 1.f;
    else if (t < 10.08)
        m.scale = 1.f + .07f * smooth(t, 9.98, 10.08);
    else
        m.scale = 1.07f - .97f * smooth(t, 10.08, 10.43);
    m.expansion = smooth(t, 1.15, 2.52) * (1.f - smooth(t, 8.925, 9.345));
    m.logo = 1.f - smooth(t, 1.995, 2.415) + smooth(t, 9.45, 9.975);
    m.emblem = smooth(t, 2.10, 2.52) * (1.f - smooth(t, 8.82, 9.345));
    const float enter = smooth(t, 2.10, 2.625), leave = smooth(t, 8.295, 8.82);
    m.text = enter * (1.f - leave);
    m.text_offset = 12.f * (1.f - enter - leave);
    // A soft luminance pulse in the round badge at either end of the sequence.
    const float arrival = smooth(t, .55, .82) * (1.f - smooth(t, .82, 1.15));
    const float departure = smooth(t, 9.345, 9.70) * (1.f - smooth(t, 9.70, 10.08));
    m.pulse = arrival + departure;
    return m;
}

struct Geometry {
    float x, y, width, height, unit, center_x, center_y;
};

inline Geometry geometry(float screen_width, float screen_height, u32 position, const Motion& m) {
    if (screen_width <= 0.f || screen_height <= 0.f || m.scale <= 0.f)
        return {};
    const float fit = std::min(screen_width / (logical_width + 2.f * logical_margin),
                               screen_height / (logical_height * 1.10f + 2.f * logical_margin));
    const float unit = std::min(fit, std::max(.8f, screen_height / 1080.f));
    const float h = logical_height * unit * m.scale;
    const float w = (logical_height + (logical_width - logical_height) * m.expansion) * unit * m.scale;
    const float margin = logical_margin * unit;
    const float inset = margin + logical_height * unit * .5f;
    const float y = position >= 3 ? inset : screen_height - inset;
    const float x = position % 3 == 1 ? margin : position % 3 == 2 ? screen_width - margin - w :
        (screen_width - w) * .5f;
    return {x, y - h * .5f, w, h, unit, x + h * .5f, y};
}

struct Rarity {
    bool rare;
    bool percentage;
};

// The catalog's explicit rarity category is authoritative (including manual
// definitions declaring rare). Never infer rarity from Gamerscore, local
// progress, or an absent/unrecognized network percentage.
inline Rarity rarity(bool rare, double percent) {
    return {rare, rare && std::isfinite(percent) && percent >= 0.0 && percent <= 100.0};
}

class Playback {
public:
    bool active() const { return playing; }
    bool needs_draw(bool pending) const { return playing || pending; }
    double elapsed(double now) const { return std::max(0.0, now - started); }
    void begin(double now) {
        started = now;
        limit = duration;
        playing = true;
    }

    // A verified, successfully started custom PCM cue may have a quiet tail
    // longer than the visual animation. Hold the queue only for that cue,
    // with a small async-player guard; do not extend the visible animation.
    // Unknown or excessively long custom files retain the existing behavior.
    void hold_for_audio(double seconds) {
        if (playing && std::isfinite(seconds) && seconds > duration && seconds <= 30.0)
            limit = std::max(limit, seconds + .10);
    }

    // True exactly when a queued notification became the active one. If a
    // present jumps past the deadline, start the next toast now rather than
    // skipping or shortening queued notifications.
    template<typename Pop>
    bool advance(double now, bool pending, Pop&& pop) {
        if (playing && elapsed(now) < limit)
            return false;
        playing = false;
        if (!pending || !pop())
            return false;
        begin(now);
        return true;
    }

private:
    double started = 0.0;
    double limit = duration;
    bool playing = false;
};
} // namespace achievement_banner
