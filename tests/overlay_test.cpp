#include <math.h>
#include <string.h>
#include <wchar.h>

#include "gpu/hud_memory.h"
#include "gpu/overlay_telemetry.h"
#include "gpu/shader_notice.h"
#include "gpu/warm_progress.h"
#include "gpu/appearance_palette.h"
#include "gpu/achievement_toast_motion.h"
#include "gpu/achievement_toast_asset.h"
#include "gpu/achievement_sound.h"
#include "gpu/user_settings.h"
#include "test.h"

// The overlay telemetry is pure timestamp math (gpu/overlay_telemetry.cpp): these tests pin the
// ring, FPS window, percentile and rate/caching rules the HUD displays, with a synthetic clock.

static bool near(f32 a, f32 b, f32 eps) {
    return fabsf(a - b) <= eps;
}

static void test_achievement_banner() {
    using namespace achievement_banner;
    CHECK(motion(0).opacity == 0 && motion(duration).opacity == 0);
    CHECK(near(motion(.42).scale, 1.10f, .001f));
    CHECK(near(motion(.55).scale, 1.f, .001f) && motion(1.).expansion == 0);
    CHECK(motion(1.7).expansion > 0 && motion(1.7).expansion < 1.f);
    CHECK(motion(2.625).expansion == 1.f && motion(2.625).text == 1.f);
    CHECK(motion(5).emblem == 1.f && motion(5).logo == 0);
    CHECK(motion(8.55).text > 0 && motion(8.55).text < 1.f && motion(8.55).text_offset < 0);
    CHECK(motion(9.345).expansion == 0 && motion(9.975).logo == 1.f);
    CHECK(motion(10.49).opacity == 0);

    // Independent of frame rate, the centered badge and expanded capsule have
    // the same screen center. The other five guest-requested positions stay in bounds.
    const auto closed = geometry(1920, 1080, 0, motion(1.));
    const auto open = geometry(1920, 1080, 0, motion(5.));
    CHECK(near(closed.width, 75.f, .01f) && near(open.width, 355.f, .01f));
    CHECK(near(open.height, 75.f, .01f) && near(open.y + open.height, 1040.f, .01f));
    CHECK(near(closed.x + closed.width * .5f, open.x + open.width * .5f, .01f));
    CHECK(near(open.center_x, open.x + 37.5f, .01f));
    struct ScreenSize { float width, height; };
    for (u32 position = 0; position < 6; ++position) {
        for (auto size : {ScreenSize{1920, 1080}, ScreenSize{320, 180}}) {
            for (double t : {.42, 1.7, 5., 10.08}) {
                auto bounds = geometry(size.width, size.height, position, motion(t));
                CHECK(bounds.x >= 0 && bounds.y >= 0 && bounds.width >= bounds.height);
                CHECK(bounds.x + bounds.width <= size.width + .01f &&
                      bounds.y + bounds.height <= size.height + .01f);
            }
        }
    }

    // Only the explicit rarity flag identifies a rare achievement. Known zero
    // percent is valid; missing, invalid and nonfinite percentages are omitted.
    CHECK(!rarity(false, -1).rare && !rarity(false, 1).rare);
    CHECK(rarity(true, -1).rare && !rarity(true, -1).percentage);
    CHECK(rarity(true, 0).percentage && rarity(true, 1.25).percentage && rarity(true, 100).percentage);
    CHECK(!rarity(true, 101).percentage && !rarity(true, NAN).percentage);

    // No queue access at all while idle, no superseding an active animation,
    // and no loss of a next notification when a present jumps past the deadline.
    Playback player;
    int pops = 0, queued = 2;
    auto pop = [&] { ++pops; return queued-- > 0; };
    CHECK(!player.needs_draw(false));
    CHECK(!player.advance(0., false, pop) && pops == 0);
    CHECK(player.needs_draw(true) && player.advance(1., true, pop) && pops == 1);
    CHECK(!player.advance(1.5, true, pop) && pops == 1);
    CHECK(player.advance(20., true, pop) && pops == 2 && player.elapsed(20.) == 0);
    CHECK(player.needs_draw(false) && !player.advance(30., false, pop));
    CHECK(player.active());
    CHECK(!player.advance(30.5, false, pop) && !player.needs_draw(false) && pops == 2);
    CHECK(!player.advance(31., false, pop) && pops == 2);
}

static void test_achievement_toast_position() {
    using namespace achievement_banner;
    constexpr AchievementToastPosition game_default = AchievementToastPosition::GameDefault;
    CHECK(UserSettings{}.achievement_toast_position == game_default);
    CHECK(resolve_achievement_toast_position(game_default, 0) == 0);
    CHECK(resolve_achievement_toast_position(game_default, 5) == 5);
    CHECK(resolve_achievement_toast_position(game_default, 6) == 0);
    CHECK(!achievement_toast_position_from_ini(6));
    CHECK(!achievement_toast_position_from_ini(~0u));
    CHECK(parse_achievement_toast_position(L"game-default") == game_default);
    CHECK(!parse_achievement_toast_position(L""));
    CHECK(!parse_achievement_toast_position(L"7"));
    CHECK(!parse_achievement_toast_position(L"bottom"));
    CHECK(!parse_achievement_toast_position(L"top-left "));

    constexpr const wchar_t* names[] = {
        L"bottom-center", L"bottom-left", L"bottom-right",
        L"top-center", L"top-left", L"top-right",
    };
    for (unsigned i = 0; i < 6; ++i) {
        const auto preference = achievement_toast_position_from_ini(i);
        CHECK(preference && parse_achievement_toast_position(names[i]) == preference);
        for (unsigned hint = 0; hint < 6; ++hint) {
            CHECK(resolve_achievement_toast_position(game_default, hint) == hint);
            CHECK(resolve_achievement_toast_position(*preference, hint) == i);
        }
        const auto bounds = geometry(1920, 1080, resolve_achievement_toast_position(*preference, 0), motion(5.));
        const float expected_x = i % 3 == 1 ? 40.f : i % 3 == 2 ? 1525.f : 782.5f;
        const float expected_y = i >= 3 ? 40.f : 965.f;
        CHECK(near(bounds.x, expected_x, .01f));
        CHECK(near(bounds.y, expected_y, .01f));
    }
}

static void test_optional_toast_art() {
    using namespace achievement_banner;
    // A repeat may cross rows; literal pixels and row padding stay exact.
    const u8 alpha[] = {0x82, 127, 0x00, 255};
    u8 pixels[20];
    memset(pixels, 0x35, sizeof(pixels));
    CHECK(unpack_image({2, 2, 1, alpha}, pixels, 10));
    CHECK(pixels[0] == 255 && pixels[3] == 127 && pixels[7] == 127);
    CHECK(pixels[8] == 0x35 && pixels[9] == 0x35);
    CHECK(pixels[10] == 255 && pixels[13] == 127 && pixels[17] == 255);
    CHECK(pixels[18] == 0x35 && pixels[19] == 0x35);
    const u8 literal[] = {0x01, 42, 175, 13, 210, 210, 210};
    CHECK(unpack_image({2, 1, 3, literal}, pixels, 10));
    CHECK(pixels[0] == 42 && pixels[1] == 175 && pixels[2] == 13 && pixels[3] == 255);
    CHECK(pixels[4] == 210 && pixels[7] == 255);
    CHECK(!unpack_image({2, 1, 3, literal}, pixels, 7));
    CHECK(!unpack_image({2, 1, 1, alpha}, pixels, 10)); // repeat exceeds declared extent
    CHECK(!unpack_image({2, 1, 3, {literal, 5}}, pixels, 10)); // truncated literal
    CHECK(!unpack_image({1, 1, 2, literal}, pixels, 10)); // unsupported format

    CHECK(rare_frame(0) == 0 && rare_frame(2.0) == 0);
    CHECK(rare_frame(2.051) == 1 && rare_frame(5.7) == 73);
    CHECK(rare_frame(9.4) == 146 && rare_frame(10.3) == 146);
    CHECK(rare_frame(NAN) == 0);
    for (u32 i = 0; i < rare_frame_count; ++i) {
        const double t = 2.0 + (i + .5) * 7.4 / rare_frame_count;
        const auto offset = rare_frame_offset(t);
        CHECK(rare_frame(t) == i);
        CHECK(offset.x == (i % sprite_columns) * sprite_stride + 1);
        CHECK(offset.y == (i / sprite_columns) * sprite_stride + 1);
        CHECK(offset.x + sprite_frame_size < sprite_columns * sprite_stride);
        CHECK(offset.y + sprite_frame_size < sprite_rows * sprite_stride);
    }
}

static void test_achievement_sound() {
    using namespace achievement_banner;
    // Standard RIFF/PCM header only; declared samples are not in the prefix.
    // 44.1 kHz stereo 16-bit, 478,390 frames (the long closing-cue case).
    u8 wave[44] = {
        'R','I','F','F', 0,0,0,0, 'W','A','V','E',
        'f','m','t',' ', 16,0,0,0, 1,0,2,0,
        0x44,0xac,0,0, 0x10,0xb1,2,0, 4,0,16,0,
        'd','a','t','a', 0,0,0,0
    };
    constexpr u32 sample_bytes = 478390 * 4;
    auto put = [&](u32 o, u32 x) {
        for (u32 i = 0; i < 4; ++i)
            wave[o + i] = (u8)(x >> (i * 8));
    };
    put(4, sample_bytes + 36);
    put(40, sample_bytes);
    const double seconds = pcm_wave_duration(wave, sample_bytes + sizeof(wave));
    CHECK(near((float)seconds, 10.847846f, .000001f));
    CHECK(pcm_wave_duration({wave, 40}, sample_bytes + sizeof(wave)) == 0);
    CHECK(pcm_wave_duration(wave, sample_bytes + sizeof(wave) - 1) == 0);
    wave[20] = 3; // float/unsupported format
    CHECK(pcm_wave_duration(wave, sample_bytes + sizeof(wave)) == 0);
    wave[20] = 1;
    wave[32] = 3; // inconsistent block align
    CHECK(pcm_wave_duration(wave, sample_bytes + sizeof(wave)) == 0);
    wave[32] = 4;
    put(40, sample_bytes + 1); // exceeds RIFF extent/misaligned
    CHECK(pcm_wave_duration(wave, sample_bytes + sizeof(wave)) == 0);

    // Successful custom cue can hold the next queue item through the quiet
    // tail without extending any visible banner phase. The next normal toast
    // returns to 10.5 seconds and an invalid duration cannot extend it.
    Playback player;
    int popped = 0;
    auto pop = [&] { ++popped; return true; };
    CHECK(player.advance(0., true, pop) && popped == 1);
    player.hold_for_audio(seconds);
    CHECK(motion(10.5).opacity == 0.f && player.active());
    CHECK(!player.advance(10.5, true, pop) && popped == 1);
    CHECK(!player.advance(10.9, true, pop) && popped == 1);
    CHECK(player.advance(10.95, true, pop) && popped == 2);
    player.hold_for_audio(NAN);
    player.hold_for_audio(30.01);
    player.hold_for_audio(1.);
    CHECK(player.advance(21.46, true, pop) && popped == 3);
    CHECK(!player.advance(31.97, false, pop) && !player.needs_draw(false));
}

// WCAG contrast on the opaque UI surfaces; title content and user HUD opacity
// can change the final composition. Never substitute a passive/disabled color for legible body copy.
static double theme_luminance(u32 rgb) {
    auto lin = [](u32 channel) {
        const double s = channel / 255.0;
        return s <= 0.04045 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4);
    };
    return .2126 * lin(rgb >> 16) + .7152 * lin((rgb >> 8) & 255) + .0722 * lin(rgb & 255);
}

static void test_theme_colors() {
    constexpr AppearanceTheme themes[] = {AppearanceTheme::Midnight, AppearanceTheme::XboxCarbon,
                                           AppearanceTheme::Molten, AppearanceTheme::Arctic};
    constexpr u32 accents[] = {0xb4a0f8, 0x65d479, 0xf5a45b, 0x7cc4f5};
    static_assert(ARRAY_COUNT(themes) == ARRAY_COUNT(accents));
    for (size_t i = 0; i < ARRAY_COUNT(themes); ++i) {
        const auto& p = appearance_palette(themes[i]);
        CHECK(p.accent == accents[i]);
        auto readable = [](u32 lighter, u32 darker) {
            return (theme_luminance(lighter) + .05) / (theme_luminance(darker) + .05) >= 4.5;
        };
        CHECK(readable(p.fg, p.bg) && readable(p.fg, p.panel));
        CHECK(readable(p.muted, p.bg) && readable(p.muted, p.panel));
        CHECK(readable(p.accent, p.selected) && readable(p.accent, p.ink));
    }
}

static void test_warm_progress_labels() {
    const wchar_t* compute_ran = warm_ui_heading(WarmUiSet::DispatchedCompute);
    const wchar_t* compute_idle = warm_ui_heading(WarmUiSet::UnusedCompute);
    const wchar_t* graphics_drew = warm_ui_heading(WarmUiSet::DrawnGraphics);
    const wchar_t* graphics_idle = warm_ui_heading(WarmUiSet::UnusedGraphics);
    CHECK(wcscmp(compute_ran, compute_idle) != 0);
    CHECK(wcscmp(graphics_drew, graphics_idle) != 0);
    CHECK(wcscmp(compute_ran, graphics_drew) != 0);
    CHECK(wcscmp(warm_ui_heading(WarmUiSet::Cached), compute_ran) != 0);
    CHECK(wcscmp(warm_ui_action(WarmUiAction::Translating), warm_ui_action(WarmUiAction::Creating)) != 0);
    CHECK(wcscmp(warm_ui_action(WarmUiAction::Loading), warm_ui_action(WarmUiAction::Creating)) != 0);
}

static void test_hud_gpu_memory() {
    // Discrete: the local budget is the chip, and there is no second figure.
    HudGpuMemory discrete = hud_gpu_memory(false, MiB(8192), MiB(8192));
    CHECK(strcmp(discrete.label, "VRAM") == 0);
    CHECK(discrete.ceiling == MiB(8192) && !discrete.detail_label);

    // This 780M: dedicated 8088, local budget 19468. The row must not claim 19468 as VRAM.
    HudGpuMemory uma = hud_gpu_memory(true, MiB(19468), MiB(8088));
    CHECK(strcmp(uma.label, "GPU memory") == 0);
    CHECK(uma.ceiling == MiB(8088));
    CHECK(uma.detail_label && strcmp(uma.detail_label, "GPU budget") == 0 && uma.detail == MiB(19468));

    // A sub-1 GiB dedicated figure is a carveout, not the pool. Budget stays the ceiling, unnamed as VRAM.
    HudGpuMemory carveout = hud_gpu_memory(true, MiB(8000), MiB(128));
    CHECK(strcmp(carveout.label, "GPU memory") == 0);
    CHECK(carveout.ceiling == MiB(8000));
    CHECK(carveout.detail_label && strcmp(carveout.detail_label, "Dedicated") == 0 && carveout.detail == MiB(128));

    // No dedicated figure: nothing extra to show. Dedicated above the budget means the OS already
    // tightened the pool, so the ceiling is the budget and the details row names the advertisement.
    HudGpuMemory none = hud_gpu_memory(true, MiB(4096), 0);
    CHECK(none.ceiling == MiB(4096) && !none.detail_label);
    HudGpuMemory tight = hud_gpu_memory(true, MiB(6000), MiB(8000));
    CHECK(tight.ceiling == MiB(6000) && tight.detail_label && strcmp(tight.detail_label, "Dedicated") == 0);
    HudGpuMemory same = hud_gpu_memory(true, MiB(8088), MiB(8088));
    CHECK(same.ceiling == MiB(8088) && !same.detail_label);
}

void test_overlay() {
    ShaderNotice notice;
    CHECK(!notice.update(0, 0, 1000));
    const u32 baseline = shader_activity.completed.load();
    auto sample = [&](u64 now) {
        return notice.update(shader_activity.active.load(), shader_activity.completed.load() - baseline, now);
    };
    ShaderDemand program{}, pipeline{};
    {
        PipelineDemandScope context(pipeline);
        {
            ShaderCompileScope speculative;
            CHECK(!sample(1010));
        }
        CHECK(!sample(1020));
        program.request();
        CHECK(!sample(1030)); // demand alone may still hit the cache
        program.begin();
        {
            ShaderCompileScope promoted;
            CHECK(sample(1050) && notice.active == 1);
            pipeline.request();
            pipeline.request(); // two draws need the same pipeline
            CHECK(sample(1100) && notice.active == 2);
        }
        CHECK(sample(1200) && notice.active == 1);
        ShaderCompileScope cache_hit(false);
        CHECK(sample(3000) && notice.active == 1);
    }
    program.finish();
    CHECK(sample(4000) && notice.active == 0);
    CHECK(sample(4749));
    CHECK(!sample(4750));
    ShaderDemand background{};
    background.begin();
    background.finish();
    background.request(); // a draw arriving after completion needs no compile
    CHECK(!sample(4800));
    // Both starts and finishes fell between frames. A new burst extends the hold.
    CHECK(notice.update(0, 4, 6000) && notice.active == 0);
    CHECK(notice.update(0, 5, 6600));
    CHECK(notice.update(0, 5, 6800));
    CHECK(!notice.update(0, 5, 7350));

    test_warm_progress_labels();
    test_hud_gpu_memory();
    test_theme_colors();
    test_achievement_banner();
    test_achievement_toast_position();
    test_optional_toast_art();
    test_achievement_sound();
    // Ring basics: intervals and counts at a steady 100 fps (10 ms).
    {
        OverlayFrames f;
        overlay_frames_init(&f);
        CHECK(f.count == 0 && f.total == 0);
        f32 ys[8];
        CHECK(overlay_frames_intervals_ms(&f, ys, 8) == 0);
        CHECK(near(overlay_frames_fps(&f, 100000, 1000000), 0.0f, 0.001f));
        u64 t = 1000000;
        for (int i = 0; i < 5; i++) {
            overlay_frames_record(&f, t);
            t += 10000;
        }
        CHECK(f.count == 5 && f.total == 5);
        CHECK(overlay_frames_intervals_ms(&f, ys, 8) == 4);
        for (int i = 0; i < 4; i++)
            CHECK(near(ys[i], 10.0f, 0.001f));
        // Span-based FPS: 4 intervals over 40 ms is 100 fps, not 5 frames per 1 s window.
        CHECK(near(overlay_frames_fps(&f, t - 10000, 1000000), 100.0f, 0.5f));
        // Duplicate and backwards stamps are dropped, not recorded as zero/negative intervals.
        overlay_frames_record(&f, t - 10000);
        overlay_frames_record(&f, t - 20000);
        CHECK(f.total == 5 && f.count == 5);
    }

    // A stamp at t=0 is a real first stamp (the count, not last_us, gates the drop rule).
    {
        OverlayFrames f;
        overlay_frames_init(&f);
        overlay_frames_record(&f, 0);
        overlay_frames_record(&f, 10000);
        CHECK(f.count == 2);
        CHECK(near(overlay_frames_fps(&f, 10000, 1000000), 100.0f, 0.5f));
    }

    // The window slides: stamps older than the window do not count.
    {
        OverlayFrames f;
        overlay_frames_init(&f);
        u64 t = 1000000;
        for (int i = 0; i < 3; i++) { // 3 stamps at 10 ms, then a 2 s gap
            overlay_frames_record(&f, t);
            t += 10000;
        }
        t += 2000000;
        for (int i = 0; i < 11; i++) { // 11 stamps at 100 ms spacing inside the last 1 s? (1 s span)
            overlay_frames_record(&f, t);
            t += 100000;
        }
        // Last stamp t-100000; in-window (1 s) stamps are the 100 ms cadence ones: 10 intervals.
        f32 fps = overlay_frames_fps(&f, t - 100000, 1000000);
        CHECK(near(fps, 10.0f, 0.2f));
    }

    // Wrap: more stamps than the ring keeps the newest intervals only.
    {
        OverlayFrames f;
        overlay_frames_init(&f);
        u64 t = 1000000;
        for (int i = 0; i < OVERLAY_FRAME_RING + 60; i++) {
            overlay_frames_record(&f, t);
            t += 10000;
        }
        CHECK(f.count == OVERLAY_FRAME_RING);
        CHECK(f.total == OVERLAY_FRAME_RING + 60);
        f32 ys[OVERLAY_FRAME_RING];
        u32 n = overlay_frames_intervals_ms(&f, ys, OVERLAY_FRAME_RING);
        CHECK(n == OVERLAY_FRAME_RING - 1);
        for (u32 i = 0; i < n; i++)
            CHECK(near(ys[i], 10.0f, 0.001f));
        // A capped read keeps the newest intervals.
        f32 tail[2];
        CHECK(overlay_frames_intervals_ms(&f, tail, 2) == 2);
        CHECK(near(tail[0], 10.0f, 0.001f) && near(tail[1], 10.0f, 0.001f));
    }

    // Capped reads keep the NEWEST intervals when they differ.
    {
        OverlayFrames f;
        overlay_frames_init(&f);
        u64 t = 1000000;
        const u64 steps[] = {1000, 2000, 40000, 50000};
        overlay_frames_record(&f, t);
        for (u32 i = 0; i < 4; i++) {
            t += steps[i];
            overlay_frames_record(&f, t);
        }
        f32 tail[2];
        CHECK(overlay_frames_intervals_ms(&f, tail, 2) == 2);
        CHECK(near(tail[0], 40.0f, 0.001f) && near(tail[1], 50.0f, 0.001f));
        CHECK(near(overlay_frames_percentile_ms(&f, 0.0f), 1.0f, 0.001f));
        CHECK(near(overlay_frames_percentile_ms(&f, 100.0f), 50.0f, 0.001f));
        CHECK(near(overlay_frames_percentile_ms(&f, 95.0f), 50.0f, 0.001f));
        OverlayFrames empty;
        overlay_frames_init(&empty);
        CHECK(near(overlay_frames_percentile_ms(&empty, 95.0f), 0.0f, 0.001f));
    }

    // Rates and the poll cache rule.
    {
        CHECK(near(overlay_rate_per_second(200, 100, 500000), 200.0f, 0.001f));
        CHECK(near(overlay_rate_per_second(200, 100, 0), 0.0f, 0.001f));
        CHECK(near(overlay_rate_per_second(50, 100, 500000), 0.0f, 0.001f)); // counter reset
        CHECK(overlay_poll_due(1000, 0, 500000));
        CHECK(!overlay_poll_due(499999 + 1000, 1000, 500000));
        CHECK(overlay_poll_due(501000, 1000, 500000));
        CHECK(overlay_poll_due(500, 1000, 500000)); // backwards clock polls, never waits it out
    }

    printf("overlay: frame ring, fps window, percentiles, rates and poll cadence ok\n");
}
