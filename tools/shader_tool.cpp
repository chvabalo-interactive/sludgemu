// shader_tool: console shader code analysis.
//
//   shader_tool disasm <code.bin>          disassemble raw GPU code
//   shader_tool stats <dir> [name filter]  instruction statistics over the unique programs in a dump
//                                          directory; lists instructions that fail to decode
//   shader_tool translate <dir> <pipeline> <vs|ps>   translate one stage of a dumped pipeline to HLSL
//   shader_tool translate-all <dir> <out dir>        translate every unique program of a dump, write
//                                                    the HLSL and a summary of failures
//   shader_tool retranslate <dir> <out dir> [-v]     the same for a runtime dump (SLUDGE_SHADER_DUMP:
//                                                    <key>.bin code and <key>.info); HLSL goes to
//                                                    <key>_vs/ps/cs/ms.hlsl; -v lists every failure
//   shader_tool pipelines <dir>                      what the graphics packets of a dump say: stages,
//                                                    user SGPRs, clip and cull distances, mesh shapes
//   shader_tool ir-all <dir> [-v] [-o <csv>] [--stage cs|ms]   the IR front end over a runtime dump's
//                                                    compute and mesh programs (--stage: only one kind):
//                                                    coverage, failures (both front ends'),
//                                                    disagreements with the HLSL front end, ir_verify,
//                                                    timing, instruction and wave operation counts
//                                                    (-o: a CSV row per program)
//   shader_tool ir-dump <dir> <key> [--stub-memory]  one program's IR as text
//   shader_tool dxil-all <dir> [out] [--stages cvpm] [--dxc] [--pso]   the direct DXIL path over a
//                                                    runtime dump's programs (compute, vertex, pixel,
//                                                    mesh): dxil.dll validation, timing and sizes,
//                                                    signatures and pipelines against HLSL + DXC and in
//                                                    the driver (see shader_tool_dxil.cpp)
//   shader_tool lane-diff <dir> [-v] [--key <k>] [--group x y z] [--flat] [--work <n>]   wave64 compute
//                                                    programs of a runtime dump translated with two console
//                                                    lanes per desktop thread and with 64-lane waves, both
//                                                    run by an IR interpreter over the same synthetic
//                                                    memory: what they store must agree; --flat: every
//                                                    compute program built flat and with its branches
//                                                    --split: wave64 compute and mesh programs with whole
//                                                    waves and with split ones; --uniform: every address
//                                                    of a resource holds the same (see shader_tool_lanes.cpp)
//   shader_tool ir-stats <dir> [-o <csv>] [-l] [-b | -f] [key ...]   the optimized IR's instructions by
//                                                    category, in and out of loops, and how many are loop
//                                                    invariant (see shader_tool_irstats.cpp)
//   shader_tool ir-gpu <dir> [-v]                    the compute programs of a runtime dump through the
//                                                    IR front end, the DXIL lowering, dxil.dll validation
//                                                    and D3D12 pipeline creation: counts, failures
//                                                    (-v: each program's), lowering time, DXIL size
//
// Translations are for a desktop device running compute waves of 32 lanes; --wave <min> <max> (before
// the command) names another range of wave sizes.
//
// Dumps hold, per pipeline pNNNNN: _g_packet.bin, _g_meta.bin, _rs.txt (root signature as text) and
// _vs_code.bin / _ps_code.bin. `pipelines` also reads dumps naming pipelines pNNN_mSS (SS: the stages
// with code, a bit per stage in the order PS, VS, GS, ES, HS, LS, FS) with _packet.bin, _meta.bin and
// _stage<i>_code.bin.

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "gpu/code_store.h"
#include "gpu/shader_bindings.h"
#include "shader/console_pipeline.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/dxil_ops.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "shader/translate_internal.h"
#include "shader/translate_ir.h"
#include "shader/translate_rt.h"

static ShaderTarget g_target = {32, 32, true, true, true};

int dxil_all_command(int argc, char** argv, const ShaderTarget& target); // shader_tool_dxil.cpp
int lane_diff_command(int argc, char** argv);                            // shader_tool_lanes.cpp
int ir_stats_command(int argc, char** argv, const ShaderTarget& target); // shader_tool_irstats.cpp

static u8* read_file(const char* path, u32* size) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return nullptr;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    u8* data = (u8*)malloc((usize)n + 4);
    if (data && fread(data, 1, (usize)n, f) != (usize)n) {
        free(data);
        data = nullptr;
    }
    fclose(f);
    *size = (u32)n;
    return data;
}

static int disasm(const char* path) {
    u32 size = 0;
    u8* data = read_file(path, &size);
    if (!data) {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    const u32* code = (const u32*)data;
    u32 dwords = size / 4;
    u32 offset = 0;
    char text[256];
    while (offset / 4 < dwords) {
        RdnaInst in;
        if (!rdna_decode(code, dwords, offset, &in)) {
            printf("  %06X: %08X  <invalid>\n", offset, code[offset / 4]);
            offset += 4;
            continue;
        }
        if (in.op == OP_S_CODE_END)
            break;
        rdna_disassemble(in, text, sizeof(text));
        char words[40] = {};
        int n = 0;
        for (u32 i = 0; i < in.dwords && i < 3; i++)
            n += snprintf(words + n, sizeof(words) - n, "%08X ", code[offset / 4 + i]);
        printf("  %06X: %-27s %s\n", offset, words, text);
        offset += in.dwords * 4u;
    }
    free(data);
    return 0;
}

// --- stats -------------------------------------------------------------------------------------------

static u64 hash_bytes(const u8* p, u32 n) {
    u64 h = 0xcbf29ce484222325ull;
    for (u32 i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static int stats(const char* dir, const char* filter) {
    static u32 counts[OP_COUNT];
    static char first_file[OP_COUNT][64];
    static u64 seen[1 << 16];
    u32 programs = 0, unique = 0, failures = 0;
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*%s*", dir, filter ? filter : "");
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "no files match %s\n", pattern);
        return 1;
    }
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            continue;
        char path[MAX_PATH];
        snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
        u32 size = 0;
        u8* data = read_file(path, &size);
        if (!data)
            continue;
        programs++;
        u64 h = hash_bytes(data, size) | 1;
        u32 slot = (u32)h & 0xFFFF;
        bool fresh = true;
        while (seen[slot]) {
            if (seen[slot] == h) {
                fresh = false;
                break;
            }
            slot = (slot + 1) & 0xFFFF;
        }
        if (fresh) {
            seen[slot] = h;
            unique++;
            const u32* code = (const u32*)data;
            u32 dwords = size / 4;
            for (u32 offset = 0; offset / 4 < dwords;) {
                RdnaInst in;
                if (!rdna_decode(code, dwords, offset, &in)) {
                    if (failures++ < 40)
                        printf("decode failure: %s+%X: %08X %08X\n", fd.cFileName, offset, code[offset / 4],
                               offset / 4 + 1 < dwords ? code[offset / 4 + 1] : 0);
                    break;
                }
                if (in.op == OP_S_CODE_END)
                    break;
                if (!counts[in.op]++)
                    snprintf(first_file[in.op], sizeof(first_file[in.op]), "%s+%X", fd.cFileName, offset);
                offset += in.dwords * 4u;
            }
        }
        free(data);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    printf("%u programs, %u unique, %u decode failures\n", programs, unique, failures);
    // Most used first.
    for (;;) {
        u32 best = 0;
        for (u32 op = 1; op < OP_COUNT; op++)
            if (counts[op] > counts[best])
                best = op;
        if (!counts[best])
            break;
        printf("%8u  %-28s %s\n", counts[best], rdna_op_name((RdnaOp)best), first_file[best]);
        counts[best] = 0;
    }
    return 0;
}

// --- translation -------------------------------------------------------------------------------------

// The root signature dump: "flags F params N ..." then "param i type T vis V [constants N ...] [range
// type count reg space offset]...".
static bool read_root_layout(const char* path, ConsoleRootLayout* layout) {
    memset(layout, 0, sizeof(*layout));
    FILE* f = fopen(path, "r");
    if (!f)
        return false;
    unsigned flags = 0, params = 0;
    bool ok = fscanf(f, "flags %x params %u", &flags, &params) == 2 && params <= SHADER_MAX_ROOT_PARAMETERS;
    layout->flags = flags;
    layout->parameter_count = (u8)params;
    for (u32 i = 0; ok && i < params; i++) {
        int c;
        while ((c = fgetc(f)) != EOF && c != '\n') {}
        unsigned index = 0, type = 0, vis = 0;
        ok = fscanf(f, "param %u type %u vis %u", &index, &type, &vis) == 3 && index == i;
        if (!ok)
            break;
        ConsoleRootParameter& p = layout->parameters[index];
        switch (type) {
        case 0: { // table
            p.type = ROOT_TABLE;
            unsigned rt, count, reg, space, offset;
            while (true) {
                int next = fgetc(f);
                if (next != ' ') {
                    if (next != EOF)
                        ungetc(next, f);
                    break;
                }
                if (fscanf(f, "range %u %u %u %u %u", &rt, &count, &reg, &space, &offset) != 5) {
                    ok = false;
                    break;
                }
                p.sampler_table |= rt == 3;
                TableRange range = {};
                range.kind = rt == 0 ? RANGE_SRV : rt == 1 ? RANGE_UAV : RANGE_CBV;
                range.count = count;
                range.offset = offset;
                layout->append_range(p, range);
            }
            break;
        }
        case 1: {
            unsigned n = 0;
            ok = fscanf(f, " constants %u", &n) == 1;
            p.type = ROOT_CONSTANTS;
            p.constants = (u8)n;
            break;
        }
        case 2:
            p.type = ROOT_CBV;
            break;
        case 3:
            p.type = ROOT_SRV;
            break;
        default:
            p.type = ROOT_UAV;
            break;
        }
    }
    fclose(f);
    return ok;
}

// ShaderInfo for one stage of a dumped graphics pipeline. Caller owns info->ranges on success.
static bool pipeline_info(const char* dir, const char* name, bool pixel, ShaderInfo* info) {
    char path[MAX_PATH];
    u32 packet_size = 0, meta_size = 0;
    snprintf(path, sizeof(path), "%s\\%s_g_packet.bin", dir, name);
    u8* packet = read_file(path, &packet_size);
    snprintf(path, sizeof(path), "%s\\%s_g_meta.bin", dir, name);
    u8* meta = read_file(path, &meta_size);
    ConsoleRootLayout layout = {};
    snprintf(path, sizeof(path), "%s\\%s_rs.txt", dir, name);
    bool ok = packet && meta && read_root_layout(path, &layout);
    ConsoleGraphicsShaders g = {};
    ok = ok && console_parse_graphics(packet, packet_size, meta, meta_size, &g);
    if (ok) {
        memset(info, 0, sizeof(*info));
        info->stage = pixel ? SHADER_PIXEL : SHADER_VERTEX;
        console_shader_launch(pixel ? g.ps_rsrc1 : g.vs_rsrc1, pixel && g.ps_shared_vgprs, info);
        console_user_data_layout(layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, info);
        info->user_sgprs = pixel ? g.ps_user_sgprs : g.vs_user_sgprs;
        info->vs_out_cntl = pixel ? 0 : g.vs_out_cntl;
        info->ps_input_addr = g.ps_input_ena;
        info->ps_color_format = g.ps_color_format;
        info->element_count = g.element_count;
        memcpy(info->elements, g.elements, sizeof(g.elements));
    }
    if (!ok)
        layout.ranges.release();
    free(packet);
    free(meta);
    return ok;
}

static int translate_one(const char* dir, const char* name, const char* stage) {
    bool pixel = strcmp(stage, "ps") == 0;
    ShaderInfo info;
    if (!pipeline_info(dir, name, pixel, &info)) {
        fprintf(stderr, "cannot read pipeline %s\n", name);
        return 1;
    }
    char path[MAX_PATH];
    snprintf(path, sizeof(path), "%s\\%s_%s_code.bin", dir, name, stage);
    u32 size = 0;
    u8* code = read_file(path, &size);
    if (!code) {
        fprintf(stderr, "cannot read %s\n", path);
        free((void*)info.ranges);
        return 1;
    }
    TranslatedShader out = {};
    bool ok = shader_translate(code, size, info, g_target, &out);
    free((void*)info.ranges);
    if (out.hlsl.data)
        fputs(out.hlsl.data, stdout);
    if (!ok)
        fprintf(stderr, "translation failed: %s\n", out.error);
    out.hlsl.release();
    free(code);
    return ok ? 0 : 1;
}

struct FailureCount {
    char reason[160];
    u32 count;
    char example[64];
};

// A translation error without the instruction offsets in it (" at 0x1234"), so that failures group by
// what they are.
static void failure_reason(const char* error, char* out, usize size) {
    usize n = 0;
    for (const char* p = error; *p && n + 1 < size;) {
        if (!strncmp(p, " at 0x", 6)) {
            p += 6;
            while ((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || (*p >= 'A' && *p <= 'F'))
                p++;
            continue;
        }
        out[n++] = *p++;
    }
    out[n] = 0;
}

static int translate_all(const char* dir, const char* out_dir) {
    static u64 seen[1 << 16];
    static FailureCount failures[512];
    u32 failure_kinds = 0, programs = 0, translated = 0;
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\p*_g_packet.bin", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 1;
    CreateDirectoryA(out_dir, nullptr);
    TranslatedShader out = {};
    do {
        char name[16] = {};
        memcpy(name, fd.cFileName, 6);
        for (u32 stage = 0; stage < 2; stage++) {
            const char* stage_name = stage ? "ps" : "vs";
            char path[MAX_PATH];
            snprintf(path, sizeof(path), "%s\\%s_%s_code.bin", dir, name, stage_name);
            u32 size = 0;
            u8* code = read_file(path, &size);
            if (!code)
                continue;
            u64 h = (hash_bytes(code, size) ^ (stage ? 0x9e3779b97f4a7c15ull : 0)) | 1;
            u32 slot = (u32)h & 0xFFFF;
            bool fresh = true;
            while (seen[slot]) {
                if (seen[slot] == h) {
                    fresh = false;
                    break;
                }
                slot = (slot + 1) & 0xFFFF;
            }
            ShaderInfo info;
            if (!fresh || !pipeline_info(dir, name, stage == 1, &info)) {
                free(code);
                continue;
            }
            seen[slot] = h;
            programs++;
            bool translated_ok = shader_translate(code, size, info, g_target, &out);
            free((void*)info.ranges);
            if (translated_ok) {
                translated++;
                snprintf(path, sizeof(path), "%s\\%s_%s.hlsl", out_dir, name, stage_name);
                FILE* f = fopen(path, "w");
                if (f) {
                    fputs(out.hlsl.data, f);
                    fclose(f);
                }
            } else {
                // Group by reason, ignoring offsets.
                char reason[160];
                failure_reason(out.error, reason, sizeof(reason));
                u32 k = 0;
                while (k < failure_kinds && strcmp(failures[k].reason, reason) != 0)
                    k++;
                if (k == failure_kinds && failure_kinds < 512) {
                    snprintf(failures[k].reason, sizeof(failures[k].reason), "%s", reason);
                    snprintf(failures[k].example, sizeof(failures[k].example), "%s_%s", name, stage_name);
                    failure_kinds++;
                }
                if (k < failure_kinds)
                    failures[k].count++;
            }
            free(code);
        }
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    out.hlsl.release();
    printf("%u unique programs, %u translated\n", programs, translated);
    for (;;) {
        u32 best = ~0u;
        for (u32 k = 0; k < failure_kinds; k++)
            if (failures[k].count && (best == ~0u || failures[k].count > failures[best].count))
                best = k;
        if (best == ~0u)
            break;
        printf("%6u  %-90s %s\n", failures[best].count, failures[best].reason, failures[best].example);
        failures[best].count = 0;
    }
    return 0;
}

// Translates every program of a runtime dump again: code from <key>.bin, what the translator was told
// from <key>.info (a ShaderInfo of this build). Each failure's error goes to <out dir>.failures.txt (and
// with `verbose` to the console), and the inline samplers of the programs that translate (which the HLSL
// doesn't show) to <out dir>.samplers.txt.
static int retranslate(const char* dir, const char* out_dir, bool verbose) {
    static FailureCount failures[512];
    u32 failure_kinds = 0, programs = 0, translated = 0;
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 1;
    CreateDirectoryA(out_dir, nullptr);
    char list_path[MAX_PATH];
    snprintf(list_path, sizeof(list_path), "%s.failures.txt", out_dir);
    FILE* list = fopen(list_path, "w");
    snprintf(list_path, sizeof(list_path), "%s.samplers.txt", out_dir);
    FILE* sampler_list = fopen(list_path, "w");
    TranslatedShader out = {};
    do {
        char key[32] = {};
        snprintf(key, sizeof(key), "%.16s", fd.cFileName);
        char path[MAX_PATH];
        snprintf(path, sizeof(path), "%s\\%s.info", dir, key);
        u32 info_size = 0, size = 0;
        u8* info_bytes = read_file(path, &info_size);
        snprintf(path, sizeof(path), "%s\\%s.bin", dir, key);
        u8* code = read_file(path, &size);
        ShaderInfo info;
        if (!info_bytes || !code || !shader_info_decode(info_bytes, info_size, &info)) {
            fprintf(stderr, "%s: missing or incompatible input dump\n", key);
            free(info_bytes);
            free(code);
            continue;
        }
        programs++;
        static const char* const k_stage_names[4] = {"vs", "ps", "cs", "ms"};
        const char* stage = info.stage < 4 ? k_stage_names[info.stage] : "unknown";
        bool translated_ok = shader_translate(code, size, info, g_target, &out);
        free(info_bytes);
        if (translated_ok) {
            translated++;
            snprintf(path, sizeof(path), "%s\\%s_%s.hlsl", out_dir, key, stage);
            FILE* f = fopen(path, "w");
            if (f) {
                fputs(out.hlsl.data, f);
                fclose(f);
            }
            for (u32 i = 0; i < out.sampler_count && sampler_list; i++) {
                const InlineSampler& smp = out.samplers[i];
                fprintf(
                    sampler_list,
                    "%s_%s: s%u filter 0x%x address %u %u %u aniso %u compare %u border %u unnormalized %u "
                    "bias %g lod %g..%g\n",
                    key, stage, i, smp.filter, smp.address[0], smp.address[1], smp.address[2],
                    smp.max_anisotropy, smp.comparison, smp.border_color, smp.unnormalized ? 1 : 0,
                    smp.mip_bias, smp.min_lod, smp.max_lod);
            }
        } else {
            if (list)
                fprintf(list, "%s_%s: %s\n", key, stage, out.error);
            if (verbose)
                printf("%s_%s: %s\n", key, stage, out.error);
            char reason[160];
            failure_reason(out.error, reason, sizeof(reason));
            u32 k = 0;
            while (k < failure_kinds && strcmp(failures[k].reason, reason) != 0)
                k++;
            if (k == failure_kinds && failure_kinds < 512) {
                snprintf(failures[k].reason, sizeof(failures[k].reason), "%s", reason);
                snprintf(failures[k].example, sizeof(failures[k].example), "%s_%s", key, stage);
                failure_kinds++;
            }
            if (k < failure_kinds)
                failures[k].count++;
        }
        free(code);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    if (list)
        fclose(list);
    if (sampler_list)
        fclose(sampler_list);
    out.hlsl.release();
    printf("%u programs, %u translated\n", programs, translated);
    for (;;) {
        u32 best = ~0u;
        for (u32 k = 0; k < failure_kinds; k++)
            if (failures[k].count && (best == ~0u || failures[k].count > failures[best].count))
                best = k;
        if (best == ~0u)
            break;
        printf("%6u  %-90s %s\n", failures[best].count, failures[best].reason, failures[best].example);
        failures[best].count = 0;
    }
    return 0;
}

// --- IR front end ------------------------------------------------------------------------------------

// The code allocation owns the decoded metadata until the caller frees it.
bool shader_tool_load_path(const char* path, ShaderInfo* info, u8** code, u32* size) {
    char name[MAX_PATH + 8];
    snprintf(name, sizeof(name), "%s.info", path);
    u32 bytes = 0;
    u8* data = read_file(name, &bytes);
    snprintf(name, sizeof(name), "%s.bin", path);
    *code = read_file(name, size);
    bool ok = data && *code && shader_info_decode(data, bytes, info);
    if (ok && shader_info_tail_bytes(*info)) {
        usize stride = ALIGN_UP((usize)*size, 4);
        u8* storage = (u8*)realloc(*code, stride + shader_info_tail_bytes(*info));
        ok = storage != nullptr;
        if (ok) {
            *code = storage;
            shader_info_copy_tail(info, storage + stride);
        }
    }
    if (!ok) {
        free(*code);
        *code = nullptr;
    }
    free(data);
    return ok;
}

static bool load_dump(const char* dir, const char* key, ShaderInfo* info, u8** code, u32* size) {
    char path[MAX_PATH];
    snprintf(path, sizeof(path), "%s\\%s", dir, key);
    return shader_tool_load_path(path, info, code, size);
}

bool shader_tool_load_dump(const char* dir, const char* key, ShaderInfo* info, u8** code, u32* size) {
    return load_dump(dir, key, info, code, size);
}

static void count_failure(FailureCount* table, u32* kinds, const char* error, const char* example) {
    char reason[160];
    failure_reason(error, reason, sizeof(reason));
    u32 k = 0;
    while (k < *kinds && strcmp(table[k].reason, reason) != 0)
        k++;
    if (k == *kinds && *kinds < 512) {
        snprintf(table[k].reason, sizeof(table[k].reason), "%s", reason);
        snprintf(table[k].example, sizeof(table[k].example), "%s", example);
        (*kinds)++;
    }
    if (k < *kinds)
        table[k].count++;
}

// Most frequent first; `limit` lines at most.
static void print_failures(FailureCount* table, u32 kinds, u32 limit) {
    for (u32 n = 0; n < limit; n++) {
        u32 best = ~0u;
        for (u32 k = 0; k < kinds; k++)
            if (table[k].count && (best == ~0u || table[k].count > table[best].count))
                best = k;
        if (best == ~0u)
            break;
        printf("%6u  %-90s %s\n", table[best].count, table[best].reason, table[best].example);
        table[best].count = 0;
    }
}

// A message as one CSV field: its commas and line breaks become semicolons.
static void csv_field(char* text) {
    for (char* p = text; *p; p++)
        if (*p == ',' || *p == '\n')
            *p = ';';
}

static f64 seconds_now() {
    static LARGE_INTEGER frequency;
    if (!frequency.QuadPart)
        QueryPerformanceFrequency(&frequency);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (f64)now.QuadPart / (f64)frequency.QuadPart;
}

// Wave operations (dx.op wave* and quad* calls) in an optimized module: the program's cross-lane traffic,
// which folding (known EXEC, dead SCC, reused ballots) is meant to keep low.
static u32 count_wave_ops(const IrModule* m) {
    u32 n = 0;
    for (u32 b = 0; b < ir_block_count(m); b++)
        for (u32 i = 0; i < ir_inst_count(m, b); i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.opcode != IR_OP_DXOP)
                continue;
            const DxilOpInfo* op = dxil_op_info(in.aux);
            if (op && (!strncmp(op->op_class, "wave", 4) || !strncmp(op->op_class, "quad", 4)))
                n++;
        }
    return n;
}

// What one way of running the IR front end over a dump came to (ir_all).
struct IrRunStats {
    FailureCount failures[512], verify_failures[512];
    // Failures of programs the HLSL front end translates: gaps that aren't the HLSL's own refusals.
    FailureCount gap_failures[512];
    u32 kinds, verify_kinds, gap_kinds;
    u32 ok, verified, gaps;
    f64 time, max_time;
    char slowest[32];
    u64 built, final_insts, wave_ops;
};

// One program through the IR front end with `options`: counts, timing, ir_verify, wave operations. False if
// translation failed; `error` gets the failure or the ir_verify complaint. `hlsl_ok`: whether the HLSL front
// end translates the program (a failure then counts as a gap).
static bool ir_run(IrRunStats& s, const u8* code, u32 size, const ShaderInfo& info, IrModule* ir,
                   TranslatedShader* out, const IrTranslateOptions* options, const char* key, bool hlsl_ok,
                   IrShaderDesc* desc, f64* elapsed, bool* verified, u32* waves, char* error, u32 error_size) {
    f64 t0 = seconds_now();
    bool ok = shader_translate_ir(code, size, info, g_target, ir, desc, out, options);
    *elapsed = seconds_now() - t0;
    s.time += *elapsed;
    *verified = false;
    *waves = 0;
    error[0] = 0;
    if (!ok) {
        snprintf(error, error_size, "%s", out->error);
        count_failure(s.failures, &s.kinds, out->error, key);
        if (hlsl_ok) {
            s.gaps++;
            count_failure(s.gap_failures, &s.gap_kinds, out->error, key);
        }
        return false;
    }
    s.ok++;
    s.built += desc->insts_built;
    s.final_insts += desc->insts_final;
    *waves = count_wave_ops(ir);
    s.wave_ops += *waves;
    if (*elapsed > s.max_time) {
        s.max_time = *elapsed;
        snprintf(s.slowest, sizeof(s.slowest), "%s", key);
    }
    *verified = ir_verify(ir, error, error_size);
    if (*verified)
        s.verified++;
    else
        count_failure(s.verify_failures, &s.verify_kinds, error, key);
    return true;
}

static void print_ir_run(IrRunStats& s, u32 programs) {
    printf("  %u translate, %u pass ir_verify\n", s.ok, s.verified);
    if (s.ok)
        printf("  translation %.2f ms per program on average, %.2f ms at most (%s)\n"
               "  instructions %llu built, %llu after ir_optimize (%.1f%%), %llu of them wave operations\n",
               s.time * 1e3 / programs, s.max_time * 1e3, s.slowest, (unsigned long long)s.built,
               (unsigned long long)s.final_insts, s.built ? 100.0 * (f64)s.final_insts / (f64)s.built : 0.0,
               (unsigned long long)s.wave_ops);
    if (s.kinds) {
        printf("  failures by reason:\n");
        print_failures(s.failures, s.kinds, 40);
    }
    if (s.gap_kinds) {
        printf("  of them, programs the HLSL front end translates (%u):\n", s.gaps);
        print_failures(s.gap_failures, s.gap_kinds, 20);
    }
    if (s.verify_kinds) {
        printf("  ir_verify failures:\n");
        print_failures(s.verify_failures, s.verify_kinds, 20);
    }
}

// The IR front end over the compute and mesh programs (those of `stages`, a bit per ShaderStage) of a
// runtime dump: coverage (and why the others fail) against
// the HLSL front end, and where the two disagree; whether ir_verify accepts the modules, how long
// translation takes, how many instructions ir_optimize leaves and how many of them are wave operations;
// then again with memory instructions stubbed out (IrTranslateOptions), which shows what everything but
// memory covers. A row per program goes to `csv_path` if given.
static int ir_all(const char* dir, const char* csv_path, bool verbose, u32 stages) {
    static IrRunStats real, stubbed;
    static FailureCount hlsl_failures[512];
    u32 hlsl_kinds = 0;
    memset(&real, 0, sizeof(real));
    memset(&stubbed, 0, sizeof(stubbed));
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 1;
    FILE* csv = csv_path ? fopen(csv_path, "w") : nullptr;
    if (csv)
        fprintf(csv, "key,code_bytes,hlsl_ok,hlsl_us,ir_ok,ir_us,insts_built,insts_final,wave_ops,verified,"
                     "stub_ok,stub_insts_final,error,hlsl_error\n");
    IrModule* ir = ir_create();
    TranslatedShader out = {};
    IrShaderDesc desc;
    IrTranslateOptions stub = {};
    stub.stub_memory = true;
    u32 programs = 0, meshes = 0, hlsl_ok = 0;
    // The IR translates what the HLSL refuses: a refusal the IR doesn't mirror.
    u32 ir_only = 0;
    f64 hlsl_time = 0;
    do {
        char key[32] = {};
        snprintf(key, sizeof(key), "%.16s", fd.cFileName);
        ShaderInfo info;
        u8* code = nullptr;
        u32 size = 0;
        if (!load_dump(dir, key, &info, &code, &size))
            continue;
        if ((info.stage != SHADER_COMPUTE && info.stage != SHADER_MESH) || !(stages & (1u << info.stage))) {
            free(code);
            continue;
        }
        programs++;
        meshes += info.stage == SHADER_MESH;
        f64 t0 = seconds_now();
        bool h = shader_translate(code, size, info, g_target, &out);
        f64 hlsl_elapsed = seconds_now() - t0;
        hlsl_time += hlsl_elapsed;
        hlsl_ok += h;
        char hlsl_error[256] = {};
        if (!h) {
            snprintf(hlsl_error, sizeof(hlsl_error), "%s", out.error);
            count_failure(hlsl_failures, &hlsl_kinds, out.error, key);
        }
        f64 elapsed = 0, stub_elapsed = 0;
        bool verified = false, stub_verified = false;
        u32 waves = 0, stub_waves = 0;
        char error[256] = {}, stub_error[256] = {};
        bool r = ir_run(real, code, size, info, ir, &out, nullptr, key, h, &desc, &elapsed, &verified, &waves,
                        error, sizeof(error));
        u32 built = r ? desc.insts_built : 0, final_insts = r ? desc.insts_final : 0;
        if (r && !h) {
            ir_only++;
            printf("%s: the IR front end translates what the HLSL refuses: %s\n", key, hlsl_error);
        }
        bool s = ir_run(stubbed, code, size, info, ir, &out, &stub, key, h, &desc, &stub_elapsed,
                        &stub_verified, &stub_waves, stub_error, sizeof(stub_error));
        if (verbose && (!r || !verified))
            printf("%s: %s\n", key, error);
        if (csv) {
            csv_field(error);
            csv_field(hlsl_error);
            fprintf(csv, "%s,%u,%d,%.0f,%d,%.0f,%u,%u,%u,%d,%d,%u,%s,%s\n", key, size, h, hlsl_elapsed * 1e6, r,
                    elapsed * 1e6, built, final_insts, waves, verified, s, s ? desc.insts_final : 0, error,
                    hlsl_error);
        }
        free(code);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    if (csv)
        fclose(csv);
    out.hlsl.release();
    ir_destroy(ir);
    printf("%u programs (%u compute, %u mesh): HLSL front end translates %u (%.2f ms per program)\n",
           programs, programs - meshes, meshes, hlsl_ok, programs ? hlsl_time * 1e3 / programs : 0.0);
    if (hlsl_kinds) {
        printf("HLSL failures:\n");
        print_failures(hlsl_failures, hlsl_kinds, 20);
    }
    printf("IR front end:\n");
    print_ir_run(real, programs);
    printf("  translates what the HLSL refuses: %u\n", ir_only);
    printf("\nIR front end with memory instructions stubbed:\n");
    print_ir_run(stubbed, programs);
    return 0;
}

// One program of a runtime dump through the IR front end, the module as text.
static int ir_dump_one(const char* dir, const char* key, bool stub_memory) {
    ShaderInfo info;
    u8* code = nullptr;
    u32 size = 0;
    if (!load_dump(dir, key, &info, &code, &size)) {
        fprintf(stderr, "cannot load %s\\%s\n", dir, key);
        return 1;
    }
    IrModule* ir = ir_create();
    TranslatedShader out = {};
    IrShaderDesc desc;
    IrTranslateOptions options = {};
    options.stub_memory = stub_memory;
    bool ok = shader_translate_ir(code, size, info, g_target, ir, &desc, &out, &options);
    if (ok) {
        Text text = {};
        ir_dump(ir, &text);
        fputs(text.data ? text.data : "", stdout);
        text.release();
        char error[256];
        if (!ir_verify(ir, error, sizeof(error)))
            fprintf(stderr, "ir_verify: %s\n", error);
        fprintf(stderr, "%u instructions built, %u after ir_optimize; flags 0x%llx, %u resources\n",
                desc.insts_built, desc.insts_final, (unsigned long long)desc.desc.flags,
                desc.desc.resource_count);
    } else {
        fprintf(stderr, "translation failed: %s\n", out.error);
    }
    out.hlsl.release();
    ir_destroy(ir);
    free(code);
    return ok ? 0 : 1;
}

// --- ir-gpu ------------------------------------------------------------------------------------------

// A blob over memory we own, for the validator.
struct MemoryBlob : IDxcBlob {
    void* data;
    SIZE_T size;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid == __uuidof(IUnknown) || iid == __uuidof(IDxcBlob)) {
            *out = this;
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    LPVOID STDMETHODCALLTYPE GetBufferPointer() override { return data; }
    SIZE_T STDMETHODCALLTYPE GetBufferSize() override { return size; }
};

// dxil.dll's verdict on a container; its first message in `error` if invalid.
static bool validate_dxil(IDxcValidator* validator, const DxilBytes& code, char* error, u32 error_size) {
    MemoryBlob blob;
    blob.data = code.data;
    blob.size = code.size;
    IDxcOperationResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(validator->Validate(&blob, DxcValidatorFlags_Default, &result)) && result)
        result->GetStatus(&status);
    if (FAILED(status)) {
        IDxcBlobEncoding* errors = nullptr;
        if (result)
            result->GetErrorBuffer(&errors);
        const char* text = errors ? (const char*)errors->GetBufferPointer() : "?";
        u32 length = errors ? (u32)errors->GetBufferSize() : 1;
        // The first line that names an error, without the "error: " prefix and the instruction.
        const char* line = strstr(text, "error: ");
        line = line ? line + 7 : text;
        u32 n = 0;
        while (n + 1 < error_size && line + n < text + length && line[n] && line[n] != '\n' &&
               line[n] != '\r')
            n++;
        snprintf(error, error_size, "dxil.dll: %.*s", (int)n, line);
        if (errors)
            errors->Release();
    }
    if (result)
        result->Release();
    return SUCCEEDED(status);
}

// The desktop root signature the runtime gives a translated compute program (see
// hle/d3d12/root_signature.cpp), built from what the program declares: user data as root constants,
// raw root descriptors, the descriptor shadow, its inline samplers, directly indexed heaps. False with a
// reason if the device can't have it.
static bool make_root_signature(ID3D12Device* device, const DxilShaderDesc& desc, const TranslatedShader& out,
                                bool unnormalized_ok, ID3D12RootSignature** root, char* error,
                                u32 error_size) {
    D3D12_ROOT_PARAMETER1 params[IR_SHADER_MAX_RESOURCES] = {};
    D3D12_STATIC_SAMPLER_DESC1 samplers[SHADER_MAX_INLINE_SAMPLERS] = {};
    u32 param_count = 0, sampler_count = 0;
    for (u32 i = 0; i < desc.resource_count; i++) {
        const DxilResource& r = desc.resources[i];
        if (r.space == SHADER_BINDING_SPACE)
            continue;
        if (r.resource_class == DXIL_CLASS_SAMPLER) {
            if (r.lower_bound >= out.sampler_count) {
                snprintf(error, error_size, "sampler s%u past the program's %u inline samplers",
                         r.lower_bound, out.sampler_count);
                return false;
            }
            const InlineSampler& in = out.samplers[r.lower_bound];
            if (in.unnormalized && !unnormalized_ok) {
                snprintf(error, error_size, "the device has no samplers with unnormalized coordinates");
                return false;
            }
            D3D12_STATIC_SAMPLER_DESC1& d = samplers[sampler_count++];
            d.Filter = (D3D12_FILTER)in.filter;
            d.AddressU = (D3D12_TEXTURE_ADDRESS_MODE)in.address[0];
            d.AddressV = (D3D12_TEXTURE_ADDRESS_MODE)in.address[1];
            d.AddressW = (D3D12_TEXTURE_ADDRESS_MODE)in.address[2];
            d.MipLODBias = in.mip_bias;
            d.MaxAnisotropy = in.max_anisotropy;
            d.ComparisonFunc = (D3D12_COMPARISON_FUNC)in.comparison;
            d.BorderColor = (D3D12_STATIC_BORDER_COLOR)in.border_color;
            d.MinLOD = in.min_lod;
            d.MaxLOD = in.max_lod;
            d.ShaderRegister = r.lower_bound;
            d.RegisterSpace = r.space;
            d.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            d.Flags =
                in.unnormalized ? D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES : D3D12_SAMPLER_FLAG_NONE;
            continue;
        }
        D3D12_ROOT_PARAMETER1& p = params[param_count++];
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        if (r.resource_class == DXIL_CLASS_CBV) {
            p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            p.Constants.ShaderRegister = r.lower_bound;
            p.Constants.RegisterSpace = r.space;
            p.Constants.Num32BitValues = r.size / 4;
        } else if (r.kind == DXIL_KIND_RAW_BUFFER &&
                   (r.resource_class == DXIL_CLASS_SRV || r.resource_class == DXIL_CLASS_UAV)) {
            p.ParameterType = r.resource_class == DXIL_CLASS_UAV ? D3D12_ROOT_PARAMETER_TYPE_UAV
                                                                 : D3D12_ROOT_PARAMETER_TYPE_SRV;
            p.Descriptor.ShaderRegister = r.lower_bound;
            p.Descriptor.RegisterSpace = r.space;
            p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
        } else {
            snprintf(error, error_size, "a bound resource of class %u kind %u the root signature can't hold",
                     (u32)r.resource_class, (u32)r.kind);
            return false;
        }
    }
    D3D12_DESCRIPTOR_RANGE1 ranges[SHADER_ROOT_DWORDS] = {};
    u32 dwords = 0;
    for (u32 i = 0; i < param_count; i++)
        dwords += params[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
                      ? params[i].Constants.Num32BitValues : 2;
    if (!append_shader_bindings(out.bindings, params, ranges, param_count, dwords)) {
        snprintf(error, error_size, "promoted bindings exceed the root signature budget");
        return false;
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned = {};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
    versioned.Desc_1_2.NumParameters = param_count;
    versioned.Desc_1_2.pParameters = params;
    versioned.Desc_1_2.NumStaticSamplers = sampler_count;
    versioned.Desc_1_2.pStaticSamplers = samplers;
    versioned.Desc_1_2.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                               D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    ID3DBlob* blob = nullptr;
    ID3DBlob* message = nullptr;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&versioned, &blob, &message);
    if (FAILED(hr)) {
        snprintf(error, error_size, "root signature: %s",
                 message ? (const char*)message->GetBufferPointer() : "serializing failed");
        if (message)
            message->Release();
        return false;
    }
    hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root));
    blob->Release();
    if (FAILED(hr)) {
        snprintf(error, error_size, "CreateRootSignature failed (0x%08lx)", (unsigned long)hr);
        return false;
    }
    return true;
}

// The IR front end's compute programs of a runtime dump on the desktop device: each one it translates is
// lowered to DXIL, validated by dxil.dll and made into a compute pipeline over the root signature the
// runtime would give it. Counts and failures per step, lowering time, DXIL size and instruction counts.
// -v lists every failing program.
static int ir_gpu(const char* dir, bool verbose) {
    static FailureCount failures[512];
    u32 kinds = 0;
    ID3D12Device* device = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) {
        fprintf(stderr, "no D3D12 device\n");
        return 1;
    }
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_6};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
        fprintf(stderr, "no shader model 6.6\n");
        device->Release();
        return 1;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS17 o17 = {};
    bool unnormalized_ok =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS17, &o17, sizeof(o17))) &&
        o17.NonNormalizedCoordinateSamplersSupported;
    HMODULE dxil = LoadLibraryW(L"dxil.dll");
    DxcCreateInstanceProc create =
        dxil ? (DxcCreateInstanceProc)GetProcAddress(dxil, "DxcCreateInstance") : nullptr;
    IDxcValidator* validator = nullptr;
    if (!create || FAILED(create(CLSID_DxcValidator, IID_PPV_ARGS(&validator)))) {
        fprintf(stderr, "no dxil.dll\n");
        device->Release();
        return 1;
    }
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        validator->Release();
        device->Release();
        return 1;
    }
    IrModule* ir = ir_create();
    DxilLowering* lowering = dxil_lowering_create();
    static IrShaderDesc desc; // desc.desc.resources points into it
    TranslatedShader out = {};
    u32 programs = 0, translated = 0, lowered = 0, valid = 0, pipelines = 0;
    u64 dxil_bytes = 0, instructions = 0;
    f64 lower_time = 0, lower_max = 0, pipeline_time = 0;
    do {
        char key[32] = {};
        snprintf(key, sizeof(key), "%.16s", fd.cFileName);
        ShaderInfo info;
        u8* code = nullptr;
        u32 size = 0;
        if (!load_dump(dir, key, &info, &code, &size))
            continue;
        if (info.stage != SHADER_COMPUTE) {
            free(code);
            continue;
        }
        programs++;
        char error[256] = {};
        bool ok = shader_translate_ir(code, size, info, g_target, ir, &desc, &out);
        free(code);
        if (!ok) {
            snprintf(error, sizeof(error), "IR front end: %s", out.error);
        } else {
            translated++;
            if (!ir_verify(ir, error, sizeof(error))) {
                char why[256];
                snprintf(why, sizeof(why), "ir_verify: %s", error);
                memcpy(error, why, sizeof(error));
                ok = false;
            }
        }
        DxilBytes bytes;
        if (ok) {
            f64 t0 = seconds_now();
            ok = dxil_from_ir(lowering, ir, desc.desc, DXIL_HASH_RETAIL, &bytes, error, sizeof(error));
            f64 elapsed = seconds_now() - t0;
            if (ok) {
                lowered++;
                lower_time += elapsed;
                lower_max = elapsed > lower_max ? elapsed : lower_max;
                DxilLoweringStats stats = dxil_lowering_stats(lowering);
                instructions += stats.instructions;
                dxil_bytes += bytes.size;
            } else {
                char why[256];
                snprintf(why, sizeof(why), "lowering: %s", error);
                memcpy(error, why, sizeof(error));
            }
        }
        if (ok) {
            ok = validate_dxil(validator, bytes, error, sizeof(error));
            valid += ok;
        }
        ID3D12RootSignature* root = nullptr;
        if (ok)
            ok = make_root_signature(device, desc.desc, out, unnormalized_ok, &root, error, sizeof(error));
        if (ok) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = root;
            pd.CS.pShaderBytecode = bytes.data;
            pd.CS.BytecodeLength = bytes.size;
            ID3D12PipelineState* pso = nullptr;
            f64 t0 = seconds_now();
            HRESULT hr = device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
            pipeline_time += seconds_now() - t0;
            if (SUCCEEDED(hr)) {
                pipelines++;
                pso->Release();
            } else {
                snprintf(error, sizeof(error), "CreateComputePipelineState failed (0x%08lx)",
                         (unsigned long)hr);
                ok = false;
            }
        }
        if (root)
            root->Release();
        bytes.release();
        if (!ok) {
            count_failure(failures, &kinds, error, key);
            if (verbose)
                printf("%s: %s\n", key, error);
        }
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    out.hlsl.release();
    dxil_lowering_destroy(lowering);
    ir_destroy(ir);
    validator->Release();
    device->Release();
    printf("%u compute programs: %u translate to IR, %u lower to DXIL, %u validate, %u make pipelines\n",
           programs, translated, lowered, valid, pipelines);
    if (lowered)
        printf("  lowering %.3f ms per program on average, %.2f ms at most; %.1f DXIL instructions and %.0f "
               "container bytes per program\n"
               "  pipeline creation (driver) %.2f ms per program on average\n",
               lower_time * 1e3 / lowered, lower_max * 1e3, (f64)instructions / lowered,
               (f64)dxil_bytes / lowered, pipelines ? pipeline_time * 1e3 / pipelines : 0.0);
    if (kinds) {
        printf("  failures by reason:\n");
        print_failures(failures, kinds, 40);
    }
    return pipelines == programs ? 0 : 2;
}

// --- pipelines ---------------------------------------------------------------------------------------

// Distinct values (as text) with how many pipelines have each, for the pipelines report.
struct Tally {
    const char* title;
    u32 used;
    u32 dropped; // values past the table's capacity
    struct Entry {
        char text[128];
        char example[40];
        u32 count;
    } entries[256];
};

static void tally(Tally* t, const char* example, const char* format, ...) {
    char text[128];
    va_list args;
    va_start(args, format);
    vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    u32 i = 0;
    while (i < t->used && strcmp(t->entries[i].text, text) != 0)
        i++;
    if (i == t->used) {
        if (t->used == ARRAY_COUNT(t->entries)) {
            t->dropped++;
            return;
        }
        Tally::Entry& e = t->entries[t->used++];
        snprintf(e.text, sizeof(e.text), "%s", text);
        snprintf(e.example, sizeof(e.example), "%s", example);
        e.count = 0;
    }
    t->entries[i].count++;
}

// Most common first; empties the tally.
static void print_tally(Tally* t) {
    if (!t->used)
        return;
    printf("\n%s:\n", t->title);
    for (;;) {
        u32 best = ~0u;
        for (u32 i = 0; i < t->used; i++)
            if (t->entries[i].count && (best == ~0u || t->entries[i].count > t->entries[best].count))
                best = i;
        if (best == ~0u)
            break;
        printf("%8u  %-90s %s\n", t->entries[best].count, t->entries[best].text, t->entries[best].example);
        t->entries[best].count = 0;
    }
    if (t->dropped)
        printf("%8u  (more distinct values than listed)\n", t->dropped);
}

static bool file_exists(const char* path) {
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
}

// Which hardware stages of a dumped pipeline have code (a bit per stage: PS, VS, GS, ES, HS, LS, FS).
// `base` is the pipeline's name: pNNNNN for _g_packet.bin dumps (vertex and pixel shaders only), pNNN_mSS
// for _packet.bin dumps.
static u32 dumped_stages(const char* dir, const char* base, bool g_dump) {
    char path[MAX_PATH];
    u32 mask = 0;
    if (g_dump) {
        static const char* const k_names[2] = {"ps", "vs"};
        for (u32 i = 0; i < 2; i++) {
            snprintf(path, sizeof(path), "%s\\%s_%s_code.bin", dir, base, k_names[i]);
            if (file_exists(path))
                mask |= 1u << i;
        }
        return mask;
    }
    for (u32 i = 0; i < 7; i++) {
        snprintf(path, sizeof(path), "%s\\%s_stage%u_code.bin", dir, base, i);
        if (file_exists(path))
            mask |= 1u << i;
    }
    return mask;
}

static u32 packet_u32(const u8* packet, u32 size, u32 offset) {
    u32 v = 0;
    if (offset + 4 <= size)
        memcpy(&v, packet + offset, 4);
    return v;
}

static int pipelines(const char* dir) {
    static Tally failures, configs, stages, swaps, vertex_out, mesh_shapes, mesh_lds, mesh_unknown,
        geometry_other;
    failures.title = "not parsed";
    configs.title = "configurations (PACKET_CONFIG bits 1:0)";
    stages.title = "stages with code";
    swaps.title = "vertex pipelines whose +60 and +80 user SGPR counts differ";
    vertex_out.title = "PA_CL_VS_OUT_CNTL by kind of pipeline";
    mesh_shapes.title =
        "mesh pipelines: threads, vertices, primitives, user SGPRs (GS, PS), PA_CL_VS_OUT_CNTL, "
        "topology type";
    mesh_lds.title = "mesh pipelines: LDS bytes";
    mesh_unknown.title = "mesh pipelines: VGT_GS_ONCHIP_CNTL and packet dwords +116 +120 +168";
    geometry_other.title = "geometry-stage pipelines that aren't mesh pipelines (stages, input elements)";
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*_packet.bin", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "no files match %s\n", pattern);
        return 1;
    }
    u32 total = 0, parsed = 0, mesh = 0, vs_changed = 0, ps_changed = 0, with_vs = 0, with_ps = 0;
    do {
        // pNNNNN_g_packet.bin or pNNN_mSS_packet.bin; compute pipelines (_c_packet.bin) are skipped.
        char base[64];
        usize n = strlen(fd.cFileName) - strlen("_packet.bin");
        if (n < 2 || n >= sizeof(base))
            continue;
        memcpy(base, fd.cFileName, n);
        base[n] = 0;
        if (strcmp(base + n - 2, "_c") == 0)
            continue;
        bool g_dump = strcmp(base + n - 2, "_g") == 0;
        if (g_dump)
            base[n - 2] = 0;
        char path[MAX_PATH];
        u32 packet_size = 0, meta_size = 0;
        snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
        u8* packet = read_file(path, &packet_size);
        snprintf(path, sizeof(path), g_dump ? "%s\\%s_g_meta.bin" : "%s\\%s_meta.bin", dir, base);
        u8* meta = read_file(path, &meta_size);
        total++;
        ConsoleGraphicsShaders g = {};
        if (!packet || !meta || !console_parse_graphics(packet, packet_size, meta, meta_size, &g)) {
            tally(&failures, base, "%s", !packet || !meta ? "packet or metadata missing" : g.error);
            free(packet);
            free(meta);
            continue;
        }
        parsed++;
        u32 mask = dumped_stages(dir, base, g_dump);
        bool has_ps = mask & 1, has_vs = (mask >> 1) & 1, has_gs = (mask >> 2) & 1;
        tally(&configs, base, "config %u", g.config);
        tally(&stages, base, "%s%s%s%s", has_ps ? "PS " : "", has_vs ? "VS " : "", has_gs ? "GS " : "",
              mask & ~7u ? "others" : "");
        // Vertex pipelines were read with +60 as the pixel shader's user SGPR count and +80 as the vertex
        // shader's before: only those where the two differ change.
        u32 at60 = (packet_u32(packet, packet_size, PACKET_VS_RSRC2) >> 1) & 31;
        u32 at80 = (packet_u32(packet, packet_size, PACKET_PS_RSRC2) >> 1) & 31;
        with_vs += has_vs && !g.geometry;
        with_ps += has_ps && !g.geometry;
        if (at60 != at80 && !g.geometry) {
            vs_changed += has_vs;
            ps_changed += has_ps;
            tally(&swaps, base, "+60 %2u +80 %2u, %s%s%s", at60, at80, has_vs ? "VS " : "",
                  has_ps ? "PS " : "", has_gs ? "GS" : "");
        }
        bool is_mesh = console_mesh_pipeline(g, has_gs, (mask & ~5u) != 0);
        tally(&vertex_out, base, "%-10s 0x%08x",
              is_mesh      ? "mesh"
              : g.geometry ? "geometry"
                           : "vertex",
              g.vs_out_cntl);
        if (is_mesh) {
            mesh++;
            tally(&mesh_shapes, base, "%3u %3u %3u  gs %2u ps %2u  0x%08x  topology %u", g.mesh_threads,
                  g.mesh_max_vertices, g.mesh_max_primitives, g.gs_user_sgprs, g.ps_user_sgprs, g.vs_out_cntl,
                  g.primitive_topology_type);
            tally(&mesh_lds, base, "%6u", g.mesh_lds_bytes);
            tally(&mesh_unknown, base, "0x%08x  0x%08x 0x%08x 0x%08x", g.gs_onchip, g.gs_unknown[0],
                  g.gs_unknown[1], g.gs_unknown[2]);
        } else if (g.geometry) {
            tally(&geometry_other, base, "stages 0x%02x, %u input elements", mask, g.element_count);
        }
        free(packet);
        free(meta);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    printf("%u graphics pipelines, %u parsed, %u mesh pipelines\n", total, parsed, mesh);
    printf("vertex pipelines' user SGPR counts that changed register (+60 and +80 differ): %u of %u vertex "
           "shaders, %u of %u pixel shaders\n",
           vs_changed, with_vs, ps_changed, with_ps);
    Tally* all[] = {&failures,    &configs,  &stages,       &swaps,         &vertex_out,
                    &mesh_shapes, &mesh_lds, &mesh_unknown, &geometry_other};
    for (u32 i = 0; i < ARRAY_COUNT(all); i++)
        print_tally(all[i]);
    return 0;
}

// Writes program `key` of the open code store to `out` as shader dumps hold it. False if it isn't kept.
static bool export_one(const char* out, u64 key, bool quiet) {
    u8* code = nullptr;
    u32 size = 0;
    ShaderInfo info;
    if (!code_store_get(key, &code, &size, &info))
        return false;
    char path[MAX_PATH + 32];
    snprintf(path, sizeof(path), "%s\\%016llx.bin", out, (unsigned long long)key);
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(code, 1, size, f);
        fclose(f);
    }
    snprintf(path, sizeof(path), "%s\\%016llx.info", out, (unsigned long long)key);
    f = fopen(path, "wb");
    if (f) {
        usize bytes = shader_info_bytes(info);
        if (u8* data = (u8*)malloc(bytes)) {
            shader_info_encode(info, data);
            fwrite(data, 1, bytes, f);
            free(data);
        }
        fclose(f);
    }
    if (!quiet)
        printf("%016llx: %u bytes, stage %d\n", (unsigned long long)key, size, (int)info.stage);
    free(code);
    return true;
}

// Every program of the open code store under `root` that this build reads.
static int export_all(const char* root, const char* out) {
    char pattern[MAX_PATH + 16];
    snprintf(pattern, sizeof(pattern), "%scode\\*.code", root);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "no entries under %s\n", pattern);
        return 1;
    }
    u32 seen = 0, exported = 0;
    do {
        u64 key = strtoull(fd.cFileName, nullptr, 16);
        seen++;
        exported += export_one(out, key, true) ? 1 : 0;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    printf("%u entries, %u programs exported\n", seen, exported);
    return 0;
}

// Programs of the code store under `root` (a sludgemu data folder's shader_cache\, as the log names it)
// written to `out` as shader dumps hold them (<key>.bin, <key>.info), for the commands taking dumps; keys
// "all" for every program this build reads.
static int code_export(const char* root, const char* out, int count, char** keys) {
    wchar_t wroot[MAX_PATH];
    if (!MultiByteToWideChar(CP_UTF8, 0, root, -1, wroot, MAX_PATH) || !code_store_open(wroot, 36500)) {
        fprintf(stderr, "cannot open the code store under %s\n", root);
        return 1;
    }
    CreateDirectoryA(out, nullptr);
    if (count == 1 && strcmp(keys[0], "all") == 0)
        return export_all(root, out);
    int missing = 0;
    for (int i = 0; i < count; i++) {
        u64 key = strtoull(keys[i], nullptr, 16);
        if (!export_one(out, key, false)) {
            fprintf(stderr, "%016llx: not in the code store\n", (unsigned long long)key);
            missing++;
        }
    }
    return missing ? 1 : 0;
}

// --- ray tracing ------------------------------------------------------------------------------------

// The traversal analysis of every ray tracing program in a dump directory (see translate_rt.h).
static int rt_report_all(const char* dir) {
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 1;
    Text text;
    do {
        char key[32] = {};
        snprintf(key, sizeof(key), "%.16s", fd.cFileName);
        ShaderInfo info;
        u8* code = nullptr;
        u32 size = 0;
        if (!load_dump(dir, key, &info, &code, &size))
            continue;
        TranslatedShader out = {};
        Translator* t = (Translator*)calloc(1, sizeof(Translator));
        if (t && translate_prepare(*t, code, size, info, g_target, &out, false) && t->ray_tracing) {
            text.clear();
            rt_report(*t, text);
            printf("%s (%u bytes)\n%s", key, size, text.data ? text.data : "");
        } else if (t && t->ray_tracing) {
            printf("%s: %s\n", key, out.error);
        }
        if (t)
            translate_release(*t);
        free(t);
        out.hlsl.release();
        free(code);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    text.release();
    return 0;
}

int main(int argc, char** argv) {
    rdna_init();
    if (argc >= 4 && strcmp(argv[1], "--wave") == 0) {
        g_target.wave_min = (u8)atoi(argv[2]);
        g_target.wave_max = (u8)atoi(argv[3]);
        argv += 3;
        argc -= 3;
    }
    if (argc >= 5 && strcmp(argv[1], "code-export") == 0)
        return code_export(argv[2], argv[3], argc - 4, argv + 4);
    if (argc >= 3 && strcmp(argv[1], "rt-report") == 0)
        return rt_report_all(argv[2]);
    if (argc >= 3 && strcmp(argv[1], "disasm") == 0)
        return disasm(argv[2]);
    if (argc >= 5 && strcmp(argv[1], "translate") == 0)
        return translate_one(argv[2], argv[3], argv[4]);
    if (argc >= 4 && strcmp(argv[1], "translate-all") == 0)
        return translate_all(argv[2], argv[3]);
    if (argc >= 3 && strcmp(argv[1], "stats") == 0)
        return stats(argv[2], argc >= 4 ? argv[3] : nullptr);
    if (argc >= 4 && strcmp(argv[1], "retranslate") == 0)
        return retranslate(argv[2], argv[3], argc >= 5 && strcmp(argv[4], "-v") == 0);
    if (argc >= 3 && strcmp(argv[1], "pipelines") == 0)
        return pipelines(argv[2]);
    if (argc >= 3 && strcmp(argv[1], "ir-all") == 0) {
        const char* csv = nullptr;
        bool verbose = false;
        u32 stages = 1u << SHADER_COMPUTE | 1u << SHADER_MESH;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "-v") == 0)
                verbose = true;
            else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
                csv = argv[++i];
            else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) {
                i++;
                stages = strcmp(argv[i], "ms") == 0 ? 1u << SHADER_MESH : 1u << SHADER_COMPUTE;
            }
        }
        return ir_all(argv[2], csv, verbose, stages);
    }
    if (argc >= 3 && strcmp(argv[1], "ir-gpu") == 0)
        return ir_gpu(argv[2], argc >= 4 && strcmp(argv[3], "-v") == 0);
    if (argc >= 4 && strcmp(argv[1], "ir-dump") == 0)
        return ir_dump_one(argv[2], argv[3], argc >= 5 && strcmp(argv[4], "--stub-memory") == 0);
    if (argc >= 3 && strcmp(argv[1], "lane-diff") == 0)
        return lane_diff_command(argc, argv);
    if (argc >= 3 && strcmp(argv[1], "dxil-all") == 0)
        return dxil_all_command(argc, argv, g_target);
    if (argc >= 3 && strcmp(argv[1], "ir-stats") == 0)
        return ir_stats_command(argc, argv, g_target);
    fprintf(stderr,
            "usage: shader_tool [--wave <min> <max>] disasm <code.bin> | stats <dir> [filter] | "
            "translate <dir> <pipeline> <vs|ps> | translate-all <dir> <out> | retranslate <dir> <out> | "
            "pipelines <dir> | ir-all <dir> [-v] [-o <csv>] [--stage cs|ms] | ir-dump <dir> <key> "
            "[--stub-memory] | "
            "ir-gpu <dir> [-v] | dxil-all <dir> [out] [--stages cvpm] [--dxc] [--pso] [-r <runs>] [-v] | "
            "ir-stats <dir> [-o <csv>] [-l] [-b | -f] [key ...] | lane-diff <dir> [-v] [--key <k>] "
            "[--group x y z] [--flat] [--work <n>]\n");
    return 1;
}
