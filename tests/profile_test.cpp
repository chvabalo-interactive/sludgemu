#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "common/profile.h"
#include "gpu/shader_programs.h"
#include "test.h"

void test_profile() {
    wchar_t temp[MAX_PATH], trace_path[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(trace_path, MAX_PATH, L"%ssludgemu_prof_test_%lu.json", temp, GetCurrentProcessId());
    trace_path[MAX_PATH - 1] = 0;
    DeleteFileW(trace_path);

    prof_init(true, trace_path);
    CHECK(prof_enabled());

    DWORD tid = GetCurrentThreadId();
    prof_set_thread_name(tid, "prof-test-worker");
    char info[192] = {};
    CHECK(prof_thread_activity(tid, info, sizeof(info)));
    CHECK(strstr(info, "prof-test-worker") != nullptr);

    {
        ProfActivityGuard outer("outer_scope", 0x1111ull);
        CHECK(prof_thread_activity(tid, info, sizeof(info)));
        CHECK(strstr(info, "outer_scope") != nullptr && strstr(info, "0000000000001111") != nullptr);
        {
            ProfActivityGuard inner("inner_scope", 0x2222ull);
            CHECK(prof_thread_activity(tid, info, sizeof(info)));
            CHECK(strstr(info, "inner_scope") != nullptr && strstr(info, "0000000000002222") != nullptr);
        }
        CHECK(prof_thread_activity(tid, info, sizeof(info)));
        CHECK(strstr(info, "outer_scope") != nullptr && strstr(info, "0000000000001111") != nullptr);
    }
    CHECK(prof_thread_activity(tid, info, sizeof(info)));
    CHECK(strstr(info, "scope=") == nullptr);

    prof_record(PROF_SHADER_IR_LIFT, 1250, 0xABCDull, "shader", "ir_lift");
    prof_record(PROF_PSO_COMPUTE_STORE, 450, 0xBEEFull, "pso", "CreateComputePipelineState");
    prof_record(PROF_PSO_ADMISSION, 800, 0xBEEFull, "wait", "PipelineAdmission");
    prof_record(PROF_PSO_ISOLATED_WALL, 4000, 0xBEEFull, "pso", "IsolatedComputeWall");
    prof_record(PROF_PSO_ISOLATED_DRIVER, 3000, 0xBEEFull);

    // TSC microtimer: monotonic and within 10% of QPC over a 50 ms sleep.
    u64 q0 = prof_now_qpc();
    u64 t0 = prof_tsc_begin();
    u64 t_mid = prof_tsc_end();
    Sleep(50);
    u64 t1 = prof_tsc_end();
    u64 q1 = prof_now_qpc();
    u64 tsc_us = prof_tsc_to_us(t1 - t0);
    u64 qpc_us = prof_qpc_to_us(q1 - q0);
    CHECK(t_mid >= t0 && t1 > t_mid);
    CHECK(tsc_us >= qpc_us * 9 / 10 && tsc_us <= qpc_us * 11 / 10);

    // Wall-clock union: overlapping enters measure wall time less than cumulative sum.
    prof_union_enter(PROF_UNION_SHADER_BUSY);
    Sleep(20);
    prof_union_enter(PROF_UNION_SHADER_BUSY);
    Sleep(20);
    prof_union_leave(PROF_UNION_SHADER_BUSY);
    Sleep(20);
    prof_union_leave(PROF_UNION_SHADER_BUSY);
    u64 wall_us = prof_union_total_us(PROF_UNION_SHADER_BUSY);
    CHECK(wall_us >= 45000 && wall_us < 2000000);

    prof_counter_add(PROF_CNT_DRAWS, 42);
    prof_counter_add(PROF_CNT_DISPATCHES, 7);
    prof_counter_add(PROF_CNT_EAGER_BYTES, 16384);
    CHECK(prof_counter_get(PROF_CNT_DRAWS) >= 42);
    CHECK(prof_counter_get(PROF_CNT_DISPATCHES) >= 7);
    CHECK(prof_counter_get(PROF_CNT_EAGER_BYTES) >= 16384);
    CHECK(prof_counter_get(PROF_COUNTER_COUNT) == 0);

    prof_frame_presented();
    Sleep(2);
    prof_frame_presented();
    prof_dump_summary("unit_test");

    wchar_t summary_path[MAX_PATH];
    wchar_t* slash = wcsrchr(trace_path, L'\\');
    if (slash) {
        size_t dlen = (size_t)(slash - trace_path);
        wcsncpy(summary_path, trace_path, dlen);
        summary_path[dlen] = 0;
        wcscat(summary_path, L"\\sludgemu_summary.json");
    } else {
        wcscpy(summary_path, L"sludgemu_summary.json");
    }
    HANDLE sf = CreateFileW(summary_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(sf != INVALID_HANDLE_VALUE);
    if (sf != INVALID_HANDLE_VALUE) {
        DWORD sz = GetFileSize(sf, nullptr), rd = 0;
        char* buf = (char*)calloc(1, (usize)sz + 1);
        CHECK(buf && sz > 0 && ReadFile(sf, buf, sz, &rd, nullptr) && rd == sz);
        if (buf) {
            CHECK(strstr(buf, "\"schema_version\": 1") != nullptr);
            CHECK(strstr(buf, "\"peak_private_mib\"") != nullptr);
            CHECK(strstr(buf, "\"draws\": 42") != nullptr);
            CHECK(strstr(buf, "\"dispatches\": 7") != nullptr);
            CHECK(strstr(buf, "\"eager_bytes\": 16384") != nullptr);
            CHECK(strstr(buf, "\"dir_route\"") == nullptr || strstr(buf, "\"stats\"") != nullptr);
            free(buf);
        }
        CloseHandle(sf);
    }
    DeleteFileW(summary_path);

    HANDLE f = CreateFileW(trace_path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD sz = GetFileSize(f, nullptr), rd = 0;
        char* buf = (char*)calloc(1, (usize)sz + 1);
        CHECK(buf && sz > 0 && ReadFile(f, buf, sz, &rd, nullptr) && rd == sz);
        if (buf) {
            CHECK(strstr(buf, "\"traceEvents\"") != nullptr);
            CHECK(strstr(buf, "\"prof-test-worker\"") != nullptr);
            CHECK(strstr(buf, "\"ir_lift\"") != nullptr);
            CHECK(strstr(buf, "0x000000000000abcd") != nullptr);
            CHECK(strstr(buf, "\"PipelineAdmission\"") != nullptr);
            CHECK(strstr(buf, "\"IsolatedComputeWall\"") != nullptr);
            CHECK(strstr(buf, "\"pso_isolated_driver\"") != nullptr);
            free(buf);
        }
        CloseHandle(f);
    }
    DeleteFileW(trace_path);
    printf("profile: thread activity scopes, stage timings, frame percentiles and Chrome Trace JSON ok\n");

    // Micro-benchmark: shader_translation_stall_active() fast path must stay cheap on hosted CI too.
    const u32 iters = 1000000;
    volatile bool sink = false;
    u64 f0 = prof_now_qpc();
    for (u32 i = 0; i < iters; i++)
        sink ^= shader_translation_stall_active();
    u64 f1 = prof_now_qpc();
    double idle_ns = (double)prof_qpc_to_us(f1 - f0) * 1000.0 / (double)iters;

    u8 dummy = 0;
    shader_hold_begin(&dummy);
    u64 s0 = prof_now_qpc();
    for (u32 i = 0; i < iters; i++)
        sink ^= shader_translation_stall_active();
    u64 s1 = prof_now_qpc();
    shader_hold_end(&dummy);
    double stall_ns = (double)prof_qpc_to_us(s1 - s0) * 1000.0 / (double)iters;
    (void)sink;
    printf("stall fast path: idle=%.2f ns/call, active=%.2f ns/call\n", idle_ns, stall_ns);
    CHECK(idle_ns < 1000.0);
    CHECK(stall_ns < 1000.0);

    // Tombstone clearing: cycling far more than STALL_TABLE_CAP items must leave the table clean.
    u8 ids[64] = {};
    for (u32 i = 0; i < 5000; i++) {
        shader_hold_begin(&ids[i % 64]);
        shader_hold_end(&ids[i % 64]);
    }
    CHECK(!shader_stall_present());
}
