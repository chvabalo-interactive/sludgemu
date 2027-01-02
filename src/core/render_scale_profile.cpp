#include "core/render_scale_profile.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/log.h"
#include "core/title.h"

using Json = nlohmann::json;

namespace {

bool g_active = false;
float g_scale = 0.0f;
UpscaleMode g_mode = UpscaleMode::Automatic;

constexpr usize k_max_profile_bytes = MiB(1);

void set_error(RenderScalePlan* out, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(out->error, sizeof(out->error), fmt, args);
    va_end(args);
}

const char* console_name(ConsoleModel model) {
    switch (model) {
    case CONSOLE_SERIES_X: return "series_x";
    case CONSOLE_SERIES_S: return "series_s";
    case CONSOLE_ONE_X: return "one_x";
    }
    return "";
}

const char* mode_key(UpscaleMode mode) {
    switch (mode) {
    case UpscaleMode::Automatic: return "automatic";
    case UpscaleMode::Quality: return "quality";
    case UpscaleMode::Balanced: return "balanced";
    case UpscaleMode::Performance: return "performance";
    case UpscaleMode::UltraPerformance: return "ultra_performance";
    }
    return "";
}

const char* mode_label(UpscaleMode mode) {
    switch (mode) {
    case UpscaleMode::Automatic: return "Automatic";
    case UpscaleMode::Quality: return "Quality";
    case UpscaleMode::Balanced: return "Balanced";
    case UpscaleMode::Performance: return "Performance";
    case UpscaleMode::UltraPerformance: return "Ultra Performance";
    }
    return "";
}

bool is_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

int hex_val(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return 10 + (c - 'a');
    return 10 + (c - 'A');
}

bool parse_hex_u32(const Json& v, u32* out) {
    if (!v.is_string())
        return false;
    const std::string& s = v.get_ref<const std::string&>();
    if (s.size() < 3 || s[0] != '0' || (s[1] != 'x' && s[1] != 'X'))
        return false;
    for (usize i = 2; i < s.size(); i++) {
        if (!is_hex_digit(s[i]))
            return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long parsed = strtoull(s.c_str() + 2, &end, 16);
    if (errno != 0 || !end || *end != '\0' || parsed > UINT32_MAX)
        return false;
    *out = (u32)parsed;
    return true;
}

bool parse_hex_bytes(const Json& v, std::vector<u8>* out) {
    if (!v.is_string())
        return false;
    const std::string& s = v.get_ref<const std::string&>();
    out->clear();
    int hi = -1;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (hi >= 0)
                return false;
            continue;
        }
        if (!is_hex_digit(c))
            return false;
        int d = hex_val(c);
        if (hi < 0) {
            hi = d;
        } else {
            out->push_back((u8)((hi << 4) | d));
            hi = -1;
        }
    }
    return hi < 0 && !out->empty();
}

bool section_has_flags(const RenderScaleImage& image, u32 rva, u32 len, u32 required, u32 forbidden) {
    if (!image.base || !image.sections || rva > image.size || len > image.size - rva)
        return false;
    for (u32 i = 0; i < image.section_count; i++) {
        const IMAGE_SECTION_HEADER& sec = image.sections[i];
        u32 start = sec.VirtualAddress;
        u32 span = sec.Misc.VirtualSize ? sec.Misc.VirtualSize : sec.SizeOfRawData;
        if (rva >= start && (rva - start) <= span && len <= span - (rva - start))
            return (sec.Characteristics & required) == required && (sec.Characteristics & forbidden) == 0;
    }
    return false;
}

bool parse_float_target(const Json& obj, const RenderScaleImage& image, const char* label, u32* out_rva,
                        float* out_val, RenderScalePlan* err) {
    if (!obj.is_object()) {
        set_error(err, "%s target must be an object", label);
        return false;
    }
    auto it_rva = obj.find("rva");
    auto it_val = obj.find("value");
    if (it_rva == obj.end() || it_val == obj.end()) {
        set_error(err, "%s target requires rva and value", label);
        return false;
    }
    u32 rva = 0;
    if (!parse_hex_u32(*it_rva, &rva)) {
        set_error(err, "%s target has invalid rva", label);
        return false;
    }
    if (!it_val->is_number()) {
        set_error(err, "%s target value must be a number", label);
        return false;
    }
    double dv = it_val->get<double>();
    if (!isfinite(dv)) {
        set_error(err, "%s target value is not finite", label);
        return false;
    }
    float expected = (float)dv;
    if (!isfinite(expected)) {
        set_error(err, "%s target value overflows float", label);
        return false;
    }
    if (rva > image.size || image.size - rva < sizeof(float)) {
        set_error(err, "%s target rva 0x%x is out of bounds", label, rva);
        return false;
    }
    if (!section_has_flags(image, rva, sizeof(float), IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE)) {
        set_error(err, "%s target rva 0x%x is not in a read-only section", label, rva);
        return false;
    }
    float actual = 0.0f;
    memcpy(&actual, image.base + rva, sizeof(actual));
    float tol = 1e-6f * fmaxf(1.0f, fabsf(expected));
    if (!isfinite(actual) || fabsf(actual - expected) > tol) {
        set_error(err, "%s target float mismatch at 0x%x", label, rva);
        return false;
    }
    *out_rva = rva;
    *out_val = expected;
    return true;
}

bool compute_disp(u32 target_rva, u32 next_rva, s32* out_disp) {
    s64 d = (s64)target_rva - (s64)next_rva;
    if (d < INT32_MIN || d > INT32_MAX)
        return false;
    *out_disp = (s32)d;
    return true;
}

} // namespace

bool render_scale_plan(const char* json_text, usize json_size, const RenderScaleImage& image,
                       ConsoleModel model, UpscaleMode mode, RenderScalePlan* out) {
    if (!out)
        return false;
    *out = {};
    if (!json_text || json_size == 0 || !image.base || image.size == 0) {
        set_error(out, "empty profile or image");
        return false;
    }

    // 1. Parse JSON without exceptions, require format == 1 and non-empty builds array.
    Json doc = Json::parse(json_text, json_text + json_size, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        set_error(out, "invalid JSON profile");
        return false;
    }
    auto it_fmt = doc.find("format");
    if (it_fmt == doc.end() || (!it_fmt->is_number_unsigned() && !it_fmt->is_number_integer()) ||
        it_fmt->get<s64>() != 1) {
        set_error(out, "unsupported profile format");
        return false;
    }
    auto it_builds = doc.find("builds");
    if (it_builds == doc.end() || !it_builds->is_array() || it_builds->empty()) {
        set_error(out, "profile has no builds");
        return false;
    }

    // 2. Match first build entry for console model and PE image identity.
    const char* want_console = console_name(model);
    const Json* matched = nullptr;
    for (const Json& entry : *it_builds) {
        if (!entry.is_object())
            continue;
        auto it_con = entry.find("console");
        auto it_img = entry.find("image");
        if (it_con == entry.end() || !it_con->is_string() || it_img == entry.end() || !it_img->is_object())
            continue;
        if (it_con->get_ref<const std::string&>() != want_console)
            continue;
        auto it_size = it_img->find("size");
        auto it_ep = it_img->find("entry_point");
        u32 img_size = 0, img_ep = 0;
        if (it_size == it_img->end() || it_ep == it_img->end() || !parse_hex_u32(*it_size, &img_size) ||
            !parse_hex_u32(*it_ep, &img_ep))
            continue;
        if (img_size != image.size || img_ep != image.entry_point)
            continue;
        auto it_ts = it_img->find("timestamp");
        if (it_ts != it_img->end()) {
            u32 ts = 0;
            if (!parse_hex_u32(*it_ts, &ts) || ts != image.timestamp)
                continue;
        }
        auto it_cs = it_img->find("checksum");
        if (it_cs != it_img->end()) {
            u32 cs = 0;
            if (!parse_hex_u32(*it_cs, &cs) || cs != image.checksum)
                continue;
        }
        matched = &entry;
        break;
    }
    if (!matched) {
        set_error(out, "no matching build for console %s and image", want_console);
        return false;
    }

    // 3. Validate override kind.
    auto it_kind = matched->find("kind");
    if (it_kind == matched->end() || !it_kind->is_string() ||
        it_kind->get_ref<const std::string&>() != "rip_relative_float") {
        set_error(out, "unsupported override kind");
        return false;
    }

    // 4. Validate all guard byte signatures.
    auto it_guards = matched->find("guards");
    if (it_guards == matched->end() || !it_guards->is_array() || it_guards->empty()) {
        set_error(out, "build entry has no guards");
        return false;
    }
    for (const Json& g : *it_guards) {
        if (!g.is_object()) {
            set_error(out, "invalid guard entry");
            return false;
        }
        auto it_rva = g.find("rva");
        auto it_bytes = g.find("bytes");
        u32 rva = 0;
        std::vector<u8> bytes;
        if (it_rva == g.end() || it_bytes == g.end() || !parse_hex_u32(*it_rva, &rva) ||
            !parse_hex_bytes(*it_bytes, &bytes)) {
            set_error(out, "invalid guard rva or bytes");
            return false;
        }
        if (rva > image.size || bytes.size() > (usize)(image.size - rva)) {
            set_error(out, "guard at 0x%x exceeds image bounds", rva);
            return false;
        }
        if (memcmp(image.base + rva, bytes.data(), bytes.size()) != 0) {
            set_error(out, "guard byte mismatch at 0x%x", rva);
            return false;
        }
    }

    // 5. Validate operand/next bounds and executable section membership.
    auto it_op = matched->find("operand");
    auto it_next = matched->find("next");
    u32 operand_rva = 0, next_rva = 0;
    if (it_op == matched->end() || it_next == matched->end() || !parse_hex_u32(*it_op, &operand_rva) ||
        !parse_hex_u32(*it_next, &next_rva)) {
        set_error(out, "invalid operand or next rva");
        return false;
    }
    if (operand_rva > UINT32_MAX - 4 || operand_rva + 4 != next_rva || next_rva > image.size) {
        set_error(out, "invalid operand/next span");
        return false;
    }
    if (!section_has_flags(image, operand_rva, 4, IMAGE_SCN_MEM_EXECUTE, 0)) {
        set_error(out, "operand rva 0x%x is not in an executable section", operand_rva);
        return false;
    }

    // 6. Validate default target float in read-only memory and current instruction displacement.
    auto it_default = matched->find("default");
    if (it_default == matched->end()) {
        set_error(out, "missing default target");
        return false;
    }
    u32 default_rva = 0;
    float default_val = 0.0f;
    if (!parse_float_target(*it_default, image, "default", &default_rva, &default_val, out))
        return false;

    s32 expected_cur_disp = 0;
    if (!compute_disp(default_rva, next_rva, &expected_cur_disp)) {
        set_error(out, "default displacement out of range");
        return false;
    }
    s32 cur_disp = 0;
    memcpy(&cur_disp, image.base + operand_rva, sizeof(cur_disp));
    if (cur_disp != expected_cur_disp) {
        set_error(out, "operand displacement mismatch at 0x%x", operand_rva);
        return false;
    }

    // 7. Resolve requested mode.
    if (mode == UpscaleMode::Automatic) {
        out->write = false;
        out->operand_rva = operand_rva;
        out->displacement = expected_cur_disp;
        out->scale = default_val;
        out->mode = UpscaleMode::Automatic;
        return true;
    }

    auto it_modes = matched->find("modes");
    if (it_modes == matched->end() || !it_modes->is_object()) {
        set_error(out, "missing modes object");
        return false;
    }
    const char* key = mode_key(mode);
    auto it_target = it_modes->find(key);
    if (it_target == it_modes->end()) {
        set_error(out, "mode '%s' not present in profile", key);
        return false;
    }
    u32 target_rva = 0;
    float target_val = 0.0f;
    if (!parse_float_target(*it_target, image, key, &target_rva, &target_val, out))
        return false;

    s32 new_disp = 0;
    if (!compute_disp(target_rva, next_rva, &new_disp)) {
        set_error(out, "target displacement out of range");
        return false;
    }
    out->write = (target_rva != default_rva);
    out->operand_rva = operand_rva;
    out->displacement = new_disp;
    out->scale = target_val;
    out->mode = mode;
    return true;
}

bool render_scale_configure(const PeImage& image, ConsoleModel model, UpscaleMode mode) {
    g_active = false;
    g_scale = 0.0f;
    g_mode = UpscaleMode::Automatic;

    wchar_t path[MAX_PATH] = {};
    DWORD env_len = GetEnvironmentVariableW(L"SLUDGE_RENDER_SCALE_PROFILE", path, MAX_PATH);
    if (env_len == 0 || env_len >= MAX_PATH) {
        wchar_t dir[MAX_PATH] = {};
        if (!title_data_dir(L"compat", dir, MAX_PATH))
            return false;
        if (swprintf_s(path, MAX_PATH, L"%lsrender_scale.json", dir) < 0)
            return false;
    }

    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND)
            LOG_D("compat", "no render scale profile at %ls", path);
        else
            LOG_W("compat", "render scale profile %ls: open failed (%lu); keeping the title's render scale",
                  path, err);
        return false;
    }

    LARGE_INTEGER size = {};
    if (!GetFileSizeEx(f, &size) || size.QuadPart <= 0 || (u64)size.QuadPart > k_max_profile_bytes) {
        CloseHandle(f);
        LOG_W("compat", "render scale profile %ls: invalid file size; keeping the title's render scale",
              path);
        return false;
    }
    std::string text((usize)size.QuadPart, '\0');
    DWORD read = 0;
    BOOL ok = ReadFile(f, text.data(), (DWORD)text.size(), &read, nullptr);
    CloseHandle(f);
    if (!ok || read != text.size()) {
        LOG_W("compat", "render scale profile %ls: read failed; keeping the title's render scale", path);
        return false;
    }

    if (!image.base || image.size < sizeof(IMAGE_DOS_HEADER)) {
        LOG_W("compat", "render scale profile %ls: invalid image; keeping the title's render scale", path);
        return false;
    }
    IMAGE_NT_HEADERS64* nt = image.nt();
    RenderScaleImage desc = {};
    desc.base = image.base;
    desc.size = image.size;
    desc.entry_point = nt->OptionalHeader.AddressOfEntryPoint;
    desc.timestamp = nt->FileHeader.TimeDateStamp;
    desc.checksum = nt->OptionalHeader.CheckSum;
    desc.section_count = nt->FileHeader.NumberOfSections;
    desc.sections = IMAGE_FIRST_SECTION(nt);

    RenderScalePlan plan;
    if (!render_scale_plan(text.data(), text.size(), desc, model, mode, &plan)) {
        LOG_W("compat", "render scale profile %ls: %s; keeping the title's render scale", path, plan.error);
        return false;
    }

    if (plan.write) {
        u8* operand = image.base + plan.operand_rva;
        DWORD previous = 0;
        if (!VirtualProtect(operand, sizeof(plan.displacement), PAGE_READWRITE, &previous)) {
            LOG_W("compat", "render scale profile %ls: VirtualProtect failed (%lu); keeping the title's render scale",
                  path, GetLastError());
            return false;
        }
        memcpy(operand, &plan.displacement, sizeof(plan.displacement));
        DWORD unused = 0;
        if (!VirtualProtect(operand, sizeof(plan.displacement), previous, &unused) ||
            !FlushInstructionCache(GetCurrentProcess(), operand, sizeof(plan.displacement))) {
            FATAL("Cannot finalize render scale override (%lu)", GetLastError());
        }
    }

    g_active = true;
    g_scale = plan.scale;
    g_mode = plan.mode;
    LOG_I("compat", "render scale: internal render scale %.4f (%s) from a local compatibility profile",
          plan.scale, mode_label(plan.mode));
    return true;
}

bool render_scale_override_active() {
    return g_active;
}

float render_scale_override_scale() {
    return g_scale;
}

UpscaleMode render_scale_override_mode() {
    return g_mode;
}
