#include "hle/d3d12/pixel_link.h"

#include <string.h>

#include "shader/rdna.h"

static u32 popcount32(u32 v) {
    u32 c = 0;
    while (v) {
        v &= v - 1u;
        c++;
    }
    return c;
}

static bool input_live(const ContainerInput& item, bool input_sig) {
    return input_sig ? (item.used != 0) : ((item.mask & ~item.used) != 0);
}

static u32 count_live_registers(const ContainerInput* list, u32 count, bool input_sig) {
    bool seen[256] = {};
    u32 total = 0;
    for (u32 i = 0; i < count; i++) {
        if (!seen[list[i].reg] && input_live(list[i], input_sig)) {
            seen[list[i].reg] = true;
            total++;
        }
    }
    return total;
}

// Parameter exports and pixel shader attributes are numbered by register, system values left out; pixel
// shader inputs the code never reads (`input_sig`) and output signature elements never written
// (`!input_sig`: in DXBC OSG1, `used` is the never-written mask) get no attribute/export slot.
static u32 register_rank(const ContainerInput* list, u32 count, u8 reg, bool input_sig) {
    bool below[256] = {};
    u32 rank = 0;
    for (u32 i = 0; i < count; i++) {
        if (list[i].reg < reg && !below[list[i].reg] && input_live(list[i], input_sig)) {
            below[list[i].reg] = true;
            rank++;
        }
    }
    return rank;
}

static u32 scan_exported_params(const u8* code, u32 code_size, u8 vs_mask[32]) {
    memset(vs_mask, 0, 32);
    if (!code || code_size < 4)
        return 0;
    const u32* words = (const u32*)code;
    u32 dwords = code_size / 4;
    u32 limit = dwords * 4;
    u32 exported = 0;
    for (u32 off = 0; off + 4 <= limit;) {
        RdnaInst in;
        if (!rdna_decode(words, dwords, off, &in) || !in.dwords) {
            off += 4;
            continue;
        }
        if (in.enc == ENC_EXP && in.exp.target >= EXP_PARAM0 && in.exp.target < EXP_PARAM0 + 32) {
            u32 p = (u32)(in.exp.target - EXP_PARAM0);
            exported |= 1u << p;
            vs_mask[p] |= (u8)(in.exp.enable & 0xFu);
        }
        off += (u32)in.dwords * 4u;
    }
    return exported;
}

static u32 scan_pixel_attrs(const u8* code, u32 code_size, u8 ps_mask[32], bool* ps_f16, bool* ps_f16_high) {
    memset(ps_mask, 0, 32);
    *ps_f16 = false;
    *ps_f16_high = false;
    if (!code || code_size < 4)
        return 0;
    const u32* words = (const u32*)code;
    u32 dwords = code_size / 4;
    u32 limit = dwords * 4;
    u32 read_attrs = 0;
    for (u32 off = 0; off + 4 <= limit;) {
        RdnaInst in;
        if (!rdna_decode(words, dwords, off, &in) || !in.dwords) {
            off += 4;
            continue;
        }
        bool is_vop3_f16 = (in.enc == ENC_VOP3) &&
                           (in.op == OP_V_INTERP_P1LL_F16 || in.op == OP_V_INTERP_P1LV_F16 ||
                            in.op == OP_V_INTERP_P2_F16);
        if (in.enc == ENC_VINTRP || is_vop3_f16) {
            u32 a = (u32)(in.attr & 31u);
            u32 ch = (u32)(in.attr_chan & 3u);
            read_attrs |= 1u << a;
            ps_mask[a] |= (u8)(1u << ch);
            if (is_vop3_f16) {
                *ps_f16 = true;
                if (in.attr_high)
                    *ps_f16_high = true;
            }
        }
        off += (u32)in.dwords * 4u;
    }
    return read_attrs;
}

void console_link_mesh_params(const u8* ps_code, u32 ps_code_size, const u8 ps_input_param[32], u8 link[32]) {
    memset(link, 1, 32);
    u8 ps_mask[32];
    bool ps_f16, ps_f16_high;
    u32 read_attrs = scan_pixel_attrs(ps_code, ps_code_size, ps_mask, &ps_f16, &ps_f16_high);
    for (u32 a = 0; a < 32; a++) {
        if (!((read_attrs >> a) & 1u))
            continue;
        u32 param = ps_input_param && ps_input_param[a] ? ps_input_param[a] - 1u : a;
        u32 components = ps_mask[a] & 8 ? 4 : ps_mask[a] & 4 ? 3 : ps_mask[a] & 2 ? 2 : 1;
        if (param < 32 && link[param] < components + 1)
            link[param] = (u8)(components + 1);
    }
}

// True when `exported` contains any param below the highest attribute in `read_attrs` that
// `read_attrs` skips: leaving ps_input_param all-zeros would make linked_end == 0 and omit
// DXIL signature placeholders for those skipped params, shifting register numbers.
static bool needs_placeholders(u32 read_attrs, u32 exported) {
    if (!read_attrs)
        return false;
    u32 highest = 0;
    for (u32 a = 0; a < 32; a++)
        if ((read_attrs >> a) & 1u)
            highest = a;
    u32 below_mask = highest ? ((1u << highest) - 1u) : 0u;
    return (exported & below_mask & ~read_attrs) != 0;
}

void console_link_pixel_inputs(const ConsoleContainerShader& exporter, const ConsoleContainerShader& ps,
                               ShaderInfo* info) {
    u8 sig_link[32] = {};
    u32 used = 0;
    bool sig_complete = true;
    bool sig_moved = false;
    for (u32 k = 0; k < ps.input_count; k++) {
        const ContainerInput& in = ps.inputs[k];
        if (!in.used)
            continue;
        const ContainerInput* out = nullptr;
        for (u32 j = 0; j < exporter.output_count && !out; j++) {
            if (exporter.outputs[j].semantic_index == in.semantic_index &&
                _stricmp(exporter.outputs[j].semantic, in.semantic) == 0)
                out = &exporter.outputs[j];
        }
        if (!out || !(out->mask & ~out->used) || (in.mask & (0u - in.mask)) != (out->mask & (0u - out->mask))) {
            sig_complete = false;
            break;
        }
        u32 attr = register_rank(ps.inputs, ps.input_count, in.reg, true);
        u32 param = register_rank(exporter.outputs, exporter.output_count, out->reg, false);
        if (attr >= 32 || param >= 32 || (sig_link[attr] ? sig_link[attr] != param + 1 : (used >> param) & 1)) {
            sig_complete = false;
            break;
        }
        used |= 1u << param;
        sig_link[attr] = (u8)(param + 1);
        sig_moved |= attr != param;
    }

    bool has_code = exporter.code && exporter.code_size >= 4 && ps.code && ps.code_size >= 4;
    if (!has_code) {
        if (sig_complete && sig_moved)
            memcpy(info->ps_input_param, sig_link, sizeof(sig_link));
        return;
    }

    u8 vs_mask[32];
    u8 ps_mask[32];
    bool ps_f16 = false;
    bool ps_f16_high = false;
    u32 exported = scan_exported_params(exporter.code, exporter.code_size, vs_mask);
    u32 read_attrs = scan_pixel_attrs(ps.code, ps.code_size, ps_mask, &ps_f16, &ps_f16_high);
    if (!read_attrs || !exported)
        return;

    u32 osg_live = count_live_registers(exporter.outputs, exporter.output_count, false);
    u32 isg_live = count_live_registers(ps.inputs, ps.input_count, true);
    bool packed_mismatch = (ps_f16_high || (ps_f16 && isg_live != popcount32(read_attrs))) &&
                           (osg_live != popcount32(exported));
    bool sig_ok = sig_complete && !packed_mismatch;
    for (u32 a = 0; a < 32 && sig_ok; a++) {
        if (!((read_attrs >> a) & 1u))
            continue;
        if (!sig_link[a]) {
            sig_ok = false;
            break;
        }
        u32 p = (u32)(sig_link[a] - 1u);
        if (!((exported >> p) & 1u)) {
            sig_ok = false;
            break;
        }
    }
    if (sig_ok) {
        if (sig_moved || needs_placeholders(read_attrs, exported))
            memcpy(info->ps_input_param, sig_link, sizeof(sig_link));
        return;
    }

    // Hardware fallback for shaders whose 16-bit interpolators were packed into fewer hardware
    // param/attr slots than logical DXBC OSG1/ISG1 registers.
    bool id_ok = (read_attrs & ~exported) == 0;
    for (u32 a = 0; a < 32 && id_ok; a++) {
        if (((read_attrs >> a) & 1u) && (ps_mask[a] & ~vs_mask[a]) != 0)
            id_ok = false;
    }
    if (id_ok) {
        if (needs_placeholders(read_attrs, exported)) {
            for (u32 a = 0; a < 32; a++)
                if ((read_attrs >> a) & 1u)
                    info->ps_input_param[a] = (u8)(a + 1u);
        }
        return;
    }

    u8 packed_link[32] = {};
    u32 next_p = 0;
    bool ok = true;
    bool moved = false;
    for (u32 a = 0; a < 32; a++) {
        if (!((read_attrs >> a) & 1u))
            continue;
        u32 p = a > next_p ? a : next_p;
        while (p < 32 && (!((exported >> p) & 1u) || (ps_mask[a] & ~vs_mask[p]) != 0))
            p++;
        if (p >= 32) {
            ok = false;
            break;
        }
        packed_link[a] = (u8)(p + 1u);
        next_p = p + 1u;
        moved |= p != a;
    }
    if (ok && moved)
        memcpy(info->ps_input_param, packed_link, sizeof(packed_link));
}
