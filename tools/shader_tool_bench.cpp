// Isolated translation benchmark over a runtime shader dump directory (<key>.bin + <key>.info).
// Loads all programs into memory first, then runs shader_translate_ir + dxil_from_ir with one
// reused IrModule / IrShaderDesc / DxilLowering per thread, matching Worker in gpu/shader_programs.cpp.

#include <algorithm>
#include <atomic>
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <vector>
#include <windows.h>

#include "shader/dxil/dxil_from_ir.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"

namespace {

static u64 g_qpc_freq = 0;
static bool g_tsc_inv = false;
static double g_tsc_hz = 0.0;

static void init_timers() {
    LARGE_INTEGER f = {};
    QueryPerformanceFrequency(&f);
    g_qpc_freq = (u64)f.QuadPart;
    int info[4] = {};
    __cpuid(info, (int)0x80000000u);
    if ((u32)info[0] >= 0x80000007u) {
        __cpuid(info, (int)0x80000007u);
        g_tsc_inv = (info[3] & (1 << 8)) != 0;
    }
    if (g_tsc_inv && g_qpc_freq) {
        LARGE_INTEGER q0, q1;
        _mm_lfence();
        u64 t0 = __rdtsc();
        _mm_lfence();
        QueryPerformanceCounter(&q0);
        Sleep(50);
        _mm_lfence();
        u64 t1 = __rdtsc();
        _mm_lfence();
        QueryPerformanceCounter(&q1);
        double dq = (double)(q1.QuadPart - q0.QuadPart) / (double)g_qpc_freq;
        if (dq > 0.0 && t1 > t0)
            g_tsc_hz = (double)(t1 - t0) / dq;
    }
}

static inline u64 prof_now_qpc() {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (u64)now.QuadPart;
}

static inline u64 prof_qpc_to_us(u64 ticks) {
    if (!g_qpc_freq)
        return 0;
    return ticks / g_qpc_freq * 1000000ull + (ticks % g_qpc_freq) * 1000000ull / g_qpc_freq;
}

static inline bool prof_tsc_invariant() {
    return g_tsc_inv && g_tsc_hz > 0.0;
}

static inline u64 prof_tsc_begin() {
    if (!prof_tsc_invariant())
        return prof_now_qpc();
    _mm_lfence();
    u64 t = __rdtsc();
    _mm_lfence();
    return t;
}

static inline u64 prof_tsc_end() {
    if (!prof_tsc_invariant())
        return prof_now_qpc();
    unsigned int aux = 0;
    u64 t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

static inline u64 prof_tsc_to_us(u64 ticks) {
    if (!prof_tsc_invariant())
        return prof_qpc_to_us(ticks);
    return (u64)((double)ticks * 1e6 / g_tsc_hz);
}

struct BenchProgram {
    u64 key;
    ShaderInfo info;
    u8* code;
    u32 size;
};

struct ProgramResult {
    u64 key;
    u8 stage;
    u32 code_size;
    u32 dxil_size;
    u64 lift_us;
    u64 build_us;
    u64 opt_us;
    u64 lower_us;
    u64 total_us;
    u64 hash;
    u8 status; // 0 = ok, 1 = ir refused, 2 = dxil refused
};

static u64 fnv1a_byte(const void* data, usize size, u64 h = 0xcbf29ce484222325ull) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static u64 hash_word64(const void* data, usize size, u64 h = 0xcbf29ce484222325ull) {
    const u8* p = (const u8*)data;
    usize i = 0;
    while (i + 8 <= size) {
        u64 w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x9e3779b97f4a7c15ull;
        h ^= h >> 30;
        i += 8;
    }
    while (i < size) {
        h ^= p[i++];
        h *= 0x100000001b3ull;
    }
    h ^= (u64)size;
    h *= 0x9e3779b97f4a7c15ull;
    h ^= h >> 32;
    return h;
}

static const char* stage_short(u8 stage) {
    switch (stage) {
    case SHADER_VERTEX:
        return "vs";
    case SHADER_PIXEL:
        return "ps";
    case SHADER_COMPUTE:
        return "cs";
    case SHADER_MESH:
        return "ms";
    case SHADER_GEOMETRY:
        return "gs";
    default:
        return "??";
    }
}

static bool load_corpus(const char* dir, std::vector<BenchProgram>& out) {
    char pattern[MAX_PATH + 16];
    snprintf(pattern, sizeof(pattern), "%s\\*.info", dir);
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "dxil-bench: cannot list %s\n", pattern);
        return false;
    }
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            continue;
        size_t len = strlen(fd.cFileName);
        if (len != 21) // 16 hex + ".info"
            continue;
        char key_str[17];
        memcpy(key_str, fd.cFileName, 16);
        key_str[16] = 0;
        u64 key = strtoull(key_str, nullptr, 16);

        char path[MAX_PATH + 32];
        snprintf(path, sizeof(path), "%s\\%s.info", dir, key_str);
        FILE* fi = fopen(path, "rb");
        if (!fi)
            continue;
        ShaderInfo info = {};
        size_t rd = fread(&info, 1, sizeof(info), fi);
        fclose(fi);
        if (rd != sizeof(info))
            continue;

        snprintf(path, sizeof(path), "%s\\%s.bin", dir, key_str);
        FILE* fc = fopen(path, "rb");
        if (!fc)
            continue;
        fseek(fc, 0, SEEK_END);
        long sz = ftell(fc);
        fseek(fc, 0, SEEK_SET);
        if (sz <= 0) {
            fclose(fc);
            continue;
        }
        u8* code = (u8*)malloc((size_t)sz);
        if (!code || fread(code, 1, (size_t)sz, fc) != (size_t)sz) {
            free(code);
            fclose(fc);
            continue;
        }
        fclose(fc);
        out.push_back({key, info, code, (u32)sz});
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    std::sort(out.begin(), out.end(),
              [](const BenchProgram& a, const BenchProgram& b) { return a.key < b.key; });
    return !out.empty();
}

static u64 percentile_u64(std::vector<u64>& sorted, double p) {
    if (sorted.empty())
        return 0;
    size_t idx = (size_t)((double)(sorted.size() - 1) * p);
    return sorted[idx];
}

struct RunSummary {
    u64 wall_us;
    u64 lift_us;
    u64 build_us;
    u64 opt_us;
    u64 lower_us;
    u64 total_us;
    u64 dxil_bytes;
    u32 ok;
    u32 ir_refused;
    u32 dxil_refused;
    u64 p50_us;
    u64 p95_us;
    u64 p99_us;
    u64 max_us;
    u64 digest;
};

static RunSummary run_once(const std::vector<BenchProgram>& corpus, const ShaderTarget& target, u32 threads,
                           bool want_digest, bool capture_intern, std::vector<ProgramResult>& results,
                           std::vector<std::vector<u8>>* dxil_payloads) {
    const size_t n = corpus.size();
    results.assign(n, {});
    if (dxil_payloads)
        dxil_payloads->assign(n, {});
    std::atomic<size_t> next{0};

    u64 wall0 = prof_now_qpc();
    auto worker_fn = [&]() {
        IrModule* ir = ir_create();
        IrShaderDesc* desc = (IrShaderDesc*)calloc(1, sizeof(IrShaderDesc));
        DxilLowering* lowering = dxil_lowering_create();
        DxilBytes dxil = {};
        TranslatedShader t = {};
        char err[256];
        for (;;) {
            size_t idx = next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n)
                break;
            const BenchProgram& p = corpus[idx];
            ProgramResult r = {};
            r.key = p.key;
            r.stage = p.info.stage;
            r.code_size = p.size;

            u64 t0 = prof_tsc_begin();
            bool ok = shader_translate_ir(p.code, p.size, p.info, target, ir, desc, &t);
            u64 t1 = prof_tsc_end();
            r.lift_us = prof_tsc_to_us(t1 - t0);
            r.build_us = prof_tsc_to_us(t.ir_build_ticks);
            r.opt_us = prof_tsc_to_us(t.ir_opt_ticks);

            if (!ok) {
                r.status = 1;
            } else {
                dxil.clear();
                u64 l0 = prof_tsc_begin();
                bool lok = dxil_from_ir(lowering, ir, desc->desc, DXIL_HASH_BYPASS, &dxil, err, sizeof(err));
                u64 l1 = prof_tsc_end();
                r.lower_us = prof_tsc_to_us(l1 - l0);
                if (!lok) {
                    r.status = 2;
                } else {
                    r.dxil_size = (u32)dxil.size;
                    if (want_digest)
                        r.hash = fnv1a_byte(dxil.data, dxil.size);
                    if (capture_intern && dxil_payloads) {
                        (*dxil_payloads)[idx].assign((const u8*)dxil.data, (const u8*)dxil.data + dxil.size);
                    }
                }
            }
            r.total_us = r.lift_us + r.lower_us;
            results[idx] = r;
        }
        t.hlsl.release();
        dxil.release();
        dxil_lowering_destroy(lowering);
        ir_destroy(ir);
        free(desc);
    };

    if (threads <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (u32 i = 0; i < threads; i++)
            pool.emplace_back(worker_fn);
        for (auto& th : pool)
            th.join();
    }
    u64 wall1 = prof_now_qpc();

    RunSummary s = {};
    s.wall_us = prof_qpc_to_us(wall1 - wall0);
    std::vector<u64> durs;
    durs.reserve(n);
    u64 digest = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        const ProgramResult& r = results[i];
        s.lift_us += r.lift_us;
        s.build_us += r.build_us;
        s.opt_us += r.opt_us;
        s.lower_us += r.lower_us;
        s.total_us += r.total_us;
        s.dxil_bytes += r.dxil_size;
        if (r.status == 0)
            s.ok++;
        else if (r.status == 1)
            s.ir_refused++;
        else
            s.dxil_refused++;
        durs.push_back(r.total_us);
        if (want_digest) {
            digest = fnv1a_byte(&r.key, sizeof(r.key), digest);
            digest = fnv1a_byte(&r.status, sizeof(r.status), digest);
            digest = fnv1a_byte(&r.dxil_size, sizeof(r.dxil_size), digest);
            digest = fnv1a_byte(&r.hash, sizeof(r.hash), digest);
        }
    }
    std::sort(durs.begin(), durs.end());
    s.p50_us = percentile_u64(durs, 0.50);
    s.p95_us = percentile_u64(durs, 0.95);
    s.p99_us = percentile_u64(durs, 0.99);
    s.max_us = durs.empty() ? 0 : durs.back();
    s.digest = digest;
    return s;
}

static u64 median_u64(std::vector<u64> v) {
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void bench_intern_hash(const std::vector<std::vector<u8>>& payloads) {
    u64 total_bytes = 0;
    size_t count = 0;
    for (const auto& p : payloads) {
        if (p.size() >= 16) {
            total_bytes += p.size();
            count++;
        }
    }
    if (!count)
        return;

    const int rounds = 5;
    std::vector<u64> fnv_both_us, word_both_us, word_cached_us;
    volatile u64 sink = 0;
    for (int r = 0; r < rounds; r++) {
        // Baseline: byte-wise FNV on intern AND again on release (current shader_programs.cpp).
        u64 t0 = prof_now_qpc();
        u64 acc = 0;
        for (const auto& p : payloads) {
            if (p.size() < 16)
                continue;
            acc ^= fnv1a_byte(p.data(), p.size());
            acc ^= fnv1a_byte(p.data(), p.size());
        }
        fnv_both_us.push_back(prof_qpc_to_us(prof_now_qpc() - t0));
        sink ^= acc;

        // Word-at-a-time hash on both intern and release.
        t0 = prof_now_qpc();
        acc = 0;
        for (const auto& p : payloads) {
            if (p.size() < 16)
                continue;
            acc ^= hash_word64(p.data(), p.size());
            acc ^= hash_word64(p.data(), p.size());
        }
        word_both_us.push_back(prof_qpc_to_us(prof_now_qpc() - t0));
        sink ^= acc;

        // Word-at-a-time hash on intern only; release reuses stored hash.
        t0 = prof_now_qpc();
        acc = 0;
        for (const auto& p : payloads) {
            if (p.size() < 16)
                continue;
            u64 h = hash_word64(p.data(), p.size());
            acc ^= h;
            acc += (h >> 1) | 1ull; // prevent algebraic cancellation with acc ^= h
        }
        word_cached_us.push_back(prof_qpc_to_us(prof_now_qpc() - t0));
        sink ^= acc;
    }
    u64 m_fnv = median_u64(fnv_both_us);
    u64 m_word2 = median_u64(word_both_us);
    u64 m_word1 = median_u64(word_cached_us);
    double mb = (double)total_bytes / (1024.0 * 1024.0);
    printf("intern hash bench (%zu payloads, %.1f MiB, median of %d):\n", count, mb, rounds);
    printf("  byte-FNV x2 (intern+release):  %6.2f ms (%.1f GB/s eff)\n", (double)m_fnv / 1000.0,
           m_fnv ? (mb * 2.0 / 1024.0) / ((double)m_fnv / 1e6) : 0.0);
    printf("  word64   x2 (intern+release):  %6.2f ms (%.2fx faster)\n", (double)m_word2 / 1000.0,
           m_word2 ? (double)m_fnv / (double)m_word2 : 0.0);
    printf("  word64   x1 (cached release):  %6.2f ms (%.2fx faster)\n", (double)m_word1 / 1000.0,
           m_word1 ? (double)m_fnv / (double)m_word1 : 0.0);
    (void)sink;
}

} // namespace

int dxil_bench_command(int argc, char** argv, const ShaderTarget& target) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: shader_tool dxil-bench <dir> [--threads N] [--repeat R] [--top K] [--digest] "
                "[--intern]\n");
        return 1;
    }
    const char* dir = argv[2];
    u32 threads = 1;
    u32 repeat = 3;
    u32 top_k = 15;
    bool want_digest = false;
    bool want_intern = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = (u32)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc)
            repeat = (u32)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top") && i + 1 < argc)
            top_k = (u32)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--digest"))
            want_digest = true;
        else if (!strcmp(argv[i], "--intern"))
            want_intern = true;
        else {
            fprintf(stderr, "dxil-bench: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (!threads)
        threads = 1;
    if (!repeat)
        repeat = 1;

    rdna_init();
    init_timers();

    std::vector<BenchProgram> corpus;
    if (!load_corpus(dir, corpus))
        return 1;

    u32 stage_counts[5] = {};
    u64 stage_bytes[5] = {};
    u64 total_bin_bytes = 0;
    for (const auto& p : corpus) {
        if (p.info.stage < 5) {
            stage_counts[p.info.stage]++;
            stage_bytes[p.info.stage] += p.size;
        }
        total_bin_bytes += p.size;
    }
    printf("corpus: %zu programs, %.1f MiB code (vs=%u/%.1f MiB, ps=%u/%.1f MiB, cs=%u/%.1f MiB, "
           "ms=%u/%.1f MiB, gs=%u/%.1f MiB)\n",
           corpus.size(), (double)total_bin_bytes / (1024.0 * 1024.0), stage_counts[SHADER_VERTEX],
           (double)stage_bytes[SHADER_VERTEX] / (1024.0 * 1024.0), stage_counts[SHADER_PIXEL],
           (double)stage_bytes[SHADER_PIXEL] / (1024.0 * 1024.0), stage_counts[SHADER_COMPUTE],
           (double)stage_bytes[SHADER_COMPUTE] / (1024.0 * 1024.0), stage_counts[SHADER_MESH],
           (double)stage_bytes[SHADER_MESH] / (1024.0 * 1024.0), stage_counts[SHADER_GEOMETRY],
           (double)stage_bytes[SHADER_GEOMETRY] / (1024.0 * 1024.0));
    printf("target: wave %u..%u, threads=%u, repeat=%u, tsc_invariant=%s\n", target.wave_min, target.wave_max,
           threads, repeat, prof_tsc_invariant() ? "yes" : "no");

    std::vector<RunSummary> runs;
    std::vector<ProgramResult> results;
    std::vector<std::vector<u8>> intern_payloads;
    for (u32 r = 0; r < repeat; r++) {
        bool cap = want_intern && r == repeat - 1;
        RunSummary s = run_once(corpus, target, threads, want_digest, cap, results, cap ? &intern_payloads : nullptr);
        runs.push_back(s);
        u64 prep_us = s.lift_us > (s.build_us + s.opt_us) ? s.lift_us - (s.build_us + s.opt_us) : 0;
        printf("run %u: wall=%7.1f ms  cum=%8.1f ms  (prep=%7.1f build=%7.1f opt=%7.1f lower=%7.1f ms)  "
               "p50=%.2f p95=%.2f p99=%.2f max=%.1f ms  ok=%u ir_ref=%u dxil_ref=%u  dxil=%.1f MiB",
               r + 1, (double)s.wall_us / 1000.0, (double)s.total_us / 1000.0, (double)prep_us / 1000.0,
               (double)s.build_us / 1000.0, (double)s.opt_us / 1000.0, (double)s.lower_us / 1000.0,
               (double)s.p50_us / 1000.0, (double)s.p95_us / 1000.0, (double)s.p99_us / 1000.0,
               (double)s.max_us / 1000.0, s.ok, s.ir_refused, s.dxil_refused,
               (double)s.dxil_bytes / (1024.0 * 1024.0));
        if (want_digest)
            printf("  digest=%016llx", (unsigned long long)s.digest);
        printf("\n");
    }

    if (repeat > 1) {
        std::vector<u64> walls, cums, lifts, builds, opts, lowers, p50s, p95s, p99s, maxs;
        for (const auto& s : runs) {
            walls.push_back(s.wall_us);
            cums.push_back(s.total_us);
            lifts.push_back(s.lift_us);
            builds.push_back(s.build_us);
            opts.push_back(s.opt_us);
            lowers.push_back(s.lower_us);
            p50s.push_back(s.p50_us);
            p95s.push_back(s.p95_us);
            p99s.push_back(s.p99_us);
            maxs.push_back(s.max_us);
        }
        u64 ml = median_u64(lifts), mb = median_u64(builds), mo = median_u64(opts);
        u64 mprep = ml > (mb + mo) ? ml - (mb + mo) : 0;
        u64 mw = median_u64(walls), mc = median_u64(cums);
        printf("MEDIAN: wall=%7.1f ms  cum=%8.1f ms (%.2fx)  (prep=%7.1f build=%7.1f opt=%7.1f lower=%7.1f ms)  "
               "p50=%.2f p95=%.2f p99=%.2f max=%.1f ms\n",
               (double)mw / 1000.0, (double)mc / 1000.0, mw ? (double)mc / (double)mw : 0.0,
               (double)mprep / 1000.0, (double)mb / 1000.0, (double)mo / 1000.0,
               (double)median_u64(lowers) / 1000.0, (double)median_u64(p50s) / 1000.0,
               (double)median_u64(p95s) / 1000.0, (double)median_u64(p99s) / 1000.0,
               (double)median_u64(maxs) / 1000.0);
    }

    if (top_k > 0) {
        std::sort(results.begin(), results.end(),
                  [](const ProgramResult& a, const ProgramResult& b) { return a.total_us > b.total_us; });
        u32 show = top_k < results.size() ? top_k : (u32)results.size();
        printf("top %u slowest programs:\n", show);
        for (u32 i = 0; i < show; i++) {
            const ProgramResult& r = results[i];
            u64 prep = r.lift_us > (r.build_us + r.opt_us) ? r.lift_us - (r.build_us + r.opt_us) : 0;
            printf("  %016llx %s code=%6uB dxil=%6uB total=%7.2f ms (prep=%6.2f build=%6.2f opt=%6.2f "
                   "lower=%6.2f)%s\n",
                   (unsigned long long)r.key, stage_short(r.stage), r.code_size, r.dxil_size,
                   (double)r.total_us / 1000.0, (double)prep / 1000.0, (double)r.build_us / 1000.0,
                   (double)r.opt_us / 1000.0, (double)r.lower_us / 1000.0,
                   r.status == 1 ? " [IR_REF]" : r.status == 2 ? " [DXIL_REF]" : "");
        }
    }

    if (want_intern)
        bench_intern_hash(intern_payloads);

    for (auto& p : corpus)
        free(p.code);
    return 0;
}
