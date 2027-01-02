// Unit tests for data-driven render-scale compatibility profiles (core/render_scale_profile.h).

#include <stdio.h>
#include <string.h>

#include "core/render_scale_profile.h"
#include "test.h"

namespace {

constexpr u32 k_img_size = 0x4000;
constexpr u32 k_ep = 0x1000;
constexpr u32 k_ts = 0x6789abcd;
constexpr u32 k_cs = 0x00112233;
constexpr u32 k_guard_rva = 0x1100;
constexpr u32 k_op_rva = 0x1104;
constexpr u32 k_next_rva = 0x1108;
constexpr u32 k_def_rva = 0x2000;
constexpr u32 k_bal_rva = 0x2004;
constexpr u32 k_perf_rva = 0x2008;
constexpr u32 k_ultra_rva = 0x200c;
constexpr u32 k_data_rva = 0x3000;

struct SyntheticImage {
    u8 buf[k_img_size];
    IMAGE_SECTION_HEADER secs[3];
    RenderScaleImage desc;

    SyntheticImage() {
        memset(buf, 0, sizeof(buf));
        memset(secs, 0, sizeof(secs));
        // .text RX at 0x1000..0x2000
        memcpy(secs[0].Name, ".text", 5);
        secs[0].VirtualAddress = 0x1000;
        secs[0].Misc.VirtualSize = 0x1000;
        secs[0].Characteristics = IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE;
        // .rdata R at 0x2000..0x3000
        memcpy(secs[1].Name, ".rdata", 6);
        secs[1].VirtualAddress = 0x2000;
        secs[1].Misc.VirtualSize = 0x1000;
        secs[1].Characteristics = IMAGE_SCN_MEM_READ;
        // .data RW at 0x3000..0x4000
        memcpy(secs[2].Name, ".data", 5);
        secs[2].VirtualAddress = 0x3000;
        secs[2].Misc.VirtualSize = 0x1000;
        secs[2].Characteristics = IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE;

        const u8 op[4] = {0xc5, 0xfa, 0x10, 0x05};
        memcpy(buf + k_guard_rva, op, 4);
        s32 disp = (s32)(k_def_rva - k_next_rva);
        memcpy(buf + k_op_rva, &disp, 4);

        const float f_q = 2.0f / 3.0f;
        const float f_b = 10.0f / 17.0f;
        const float f_p = 0.5f;
        const float f_u = 1.0f / 3.0f;
        memcpy(buf + k_def_rva, &f_q, 4);
        memcpy(buf + k_bal_rva, &f_b, 4);
        memcpy(buf + k_perf_rva, &f_p, 4);
        memcpy(buf + k_ultra_rva, &f_u, 4);
        memcpy(buf + k_data_rva, &f_p, 4);

        desc.base = buf;
        desc.size = k_img_size;
        desc.entry_point = k_ep;
        desc.timestamp = k_ts;
        desc.checksum = k_cs;
        desc.section_count = 3;
        desc.sections = secs;
    }
};

static const char k_valid_json[] = R"({
  "format": 1,
  "builds": [
    {
      "console": "series_s",
      "image": {
        "size": "0x4000",
        "entry_point": "0x1000",
        "timestamp": "0x6789abcd",
        "checksum": "0x00112233"
      },
      "kind": "rip_relative_float",
      "guards": [
        { "rva": "0x1100", "bytes": "c5 fa 10 05 f8 0e 00 00" }
      ],
      "operand": "0x1104",
      "next": "0x1108",
      "default": { "rva": "0x2000", "value": 0.6666666865348816 },
      "modes": {
        "quality": { "rva": "0x2000", "value": 0.6666666865348816 },
        "balanced": { "rva": "0x2004", "value": 0.5882353186607361 },
        "performance": { "rva": "0x2008", "value": 0.5 },
        "ultra_performance": { "rva": "0x200c", "value": 0.3333333432674408 }
      }
    }
  ]
})";

static bool run_plan(const char* json, const RenderScaleImage& img, ConsoleModel model, UpscaleMode mode,
                     RenderScalePlan* plan) {
    return render_scale_plan(json, strlen(json), img, model, mode, plan);
}

} // namespace

void test_render_scale_profile() {
    SyntheticImage img;
    RenderScalePlan plan;

    // 1. Valid Quality: no write needed.
    CHECK(run_plan(k_valid_json, img.desc, CONSOLE_SERIES_S, UpscaleMode::Quality, &plan));
    CHECK(!plan.write && plan.mode == UpscaleMode::Quality && plan.scale == 2.0f / 3.0f);

    // 2. Valid Balanced: writes displacement to k_bal_rva.
    CHECK(run_plan(k_valid_json, img.desc, CONSOLE_SERIES_S, UpscaleMode::Balanced, &plan));
    CHECK(plan.write && plan.operand_rva == k_op_rva &&
          plan.displacement == (s32)(k_bal_rva - k_next_rva) && plan.scale == 10.0f / 17.0f);

    // 3. Valid Performance.
    CHECK(run_plan(k_valid_json, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    CHECK(plan.write && plan.displacement == (s32)(k_perf_rva - k_next_rva) && plan.scale == 0.5f);

    // 4. Valid Ultra Performance.
    CHECK(run_plan(k_valid_json, img.desc, CONSOLE_SERIES_S, UpscaleMode::UltraPerformance, &plan));
    CHECK(plan.write && plan.displacement == (s32)(k_ultra_rva - k_next_rva) && plan.scale == 1.0f / 3.0f);

    // 5. Automatic: no write, default scale.
    CHECK(run_plan(k_valid_json, img.desc, CONSOLE_SERIES_S, UpscaleMode::Automatic, &plan));
    CHECK(!plan.write && plan.mode == UpscaleMode::Automatic && plan.scale == 2.0f / 3.0f);

    // 6. Wrong console model.
    CHECK(!run_plan(k_valid_json, img.desc, CONSOLE_SERIES_X, UpscaleMode::Performance, &plan));

    // 7. Wrong image size.
    {
        RenderScaleImage bad = img.desc;
        bad.size = 0x5000;
        CHECK(!run_plan(k_valid_json, bad, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 8. Wrong entry point.
    {
        RenderScaleImage bad = img.desc;
        bad.entry_point = 0x1010;
        CHECK(!run_plan(k_valid_json, bad, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 9. Wrong optional timestamp / checksum.
    {
        RenderScaleImage bad = img.desc;
        bad.timestamp = 0xdeadbeef;
        CHECK(!run_plan(k_valid_json, bad, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
        bad = img.desc;
        bad.checksum = 0xdeadbeef;
        CHECK(!run_plan(k_valid_json, bad, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 10. Guard byte mismatch.
    {
        SyntheticImage bad;
        bad.buf[k_guard_rva] ^= 0xff;
        CHECK(!run_plan(k_valid_json, bad.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 11. Operand outside RX section & current displacement mismatch.
    {
        const char bad_op[] = R"({
          "format": 1, "builds": [{ "console": "series_s",
            "image": {"size": "0x4000", "entry_point": "0x1000"},
            "kind": "rip_relative_float",
            "guards": [{"rva": "0x1100", "bytes": "c5"}],
            "operand": "0x2000", "next": "0x2004",
            "default": {"rva": "0x2000", "value": 0.6666666865348816},
            "modes": {"performance": {"rva": "0x2008", "value": 0.5}} }] })";
        CHECK(!run_plan(bad_op, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));

        SyntheticImage bad_disp;
        s32 wrong = 0x1234;
        memcpy(bad_disp.buf + k_op_rva, &wrong, 4);
        CHECK(!run_plan(k_valid_json, bad_disp.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 12. Target float mismatch & target in writable .data section.
    {
        const char bad_val[] = R"({
          "format": 1, "builds": [{ "console": "series_s",
            "image": {"size": "0x4000", "entry_point": "0x1000"},
            "kind": "rip_relative_float",
            "guards": [{"rva": "0x1100", "bytes": "c5"}],
            "operand": "0x1104", "next": "0x1108",
            "default": {"rva": "0x2000", "value": 0.6666666865348816},
            "modes": {"performance": {"rva": "0x2008", "value": 0.75}} }] })";
        CHECK(!run_plan(bad_val, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));

        const char bad_sec[] = R"({
          "format": 1, "builds": [{ "console": "series_s",
            "image": {"size": "0x4000", "entry_point": "0x1000"},
            "kind": "rip_relative_float",
            "guards": [{"rva": "0x1100", "bytes": "c5"}],
            "operand": "0x1104", "next": "0x1108",
            "default": {"rva": "0x2000", "value": 0.6666666865348816},
            "modes": {"performance": {"rva": "0x3000", "value": 0.5}} }] })";
        CHECK(!run_plan(bad_sec, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    // 13. Unsupported format, malformed JSON, wrong types, missing mode, overflowed RVA.
    {
        const char bad_fmt[] = R"({"format": 2, "builds": []})";
        CHECK(!run_plan(bad_fmt, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
        CHECK(!run_plan("{not json", img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
        const char bad_types[] = R"({
          "format": 1, "builds": [{ "console": 123,
            "image": {"size": 16384, "entry_point": "0x1000"} }] })";
        CHECK(!run_plan(bad_types, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
        const char missing_mode[] = R"({
          "format": 1, "builds": [{ "console": "series_s",
            "image": {"size": "0x4000", "entry_point": "0x1000"},
            "kind": "rip_relative_float",
            "guards": [{"rva": "0x1100", "bytes": "c5"}],
            "operand": "0x1104", "next": "0x1108",
            "default": {"rva": "0x2000", "value": 0.6666666865348816},
            "modes": {"balanced": {"rva": "0x2004", "value": 0.5882353186607361}} }] })";
        CHECK(!run_plan(missing_mode, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
        const char bad_rva[] = R"({
          "format": 1, "builds": [{ "console": "series_s",
            "image": {"size": "0x4000", "entry_point": "0x1000"},
            "kind": "rip_relative_float",
            "guards": [{"rva": "0xfffffffd", "bytes": "c5 fa 10 05"}],
            "operand": "0x1104", "next": "0x1108",
            "default": {"rva": "0x2000", "value": 0.6666666865348816},
            "modes": {"performance": {"rva": "0x2008", "value": 0.5}} }] })";
        CHECK(!run_plan(bad_rva, img.desc, CONSOLE_SERIES_S, UpscaleMode::Performance, &plan));
    }

    printf("render scale profile: validation and planning ok\n");
}
