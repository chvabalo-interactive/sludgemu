#include "gpu/gpu_timings.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/str.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"

#define GT_MAX_SPANS  65536u
#define GT_MAX_SLOTS  (GT_MAX_SPANS * 2u)
#define GT_DRAIN_MS   5000u

enum GtState : long { GT_IDLE = 0, GT_ARMED = 1, GT_WRITING = 2 };

struct GtSpan {
    volatile long ready;
    u32 start_slot;
    u32 end_slot;
    u8 kind;
    u8 list_type;
    u32 arg0;
    u32 arg1;
    u32 arg2;
    u64 prog0;
    u64 prog1;
};

volatile long g_gpu_timings_armed = 0;

static struct {
    bool enabled;
    wchar_t path[MAX_PATH];
    u32 scheduled_seconds;
    u64 scheduled_ms;
    bool init_tried;
    bool ready;
    ID3D12Device* device;
    ID3D12QueryHeap* heap;
    ID3D12Resource* readback;
    const u64* ticks_cpu;
    GtSpan* spans;
    volatile long state;
    volatile long count;
    u32 presents;
    GpuTimingsExtraDumpFn extra_dump;
} g_gt;

void gpu_timings_set_extra_dump(GpuTimingsExtraDumpFn fn) {
    g_gt.extra_dump = fn;
}

static const char* kind_name(u8 k) {
    switch ((GpuTimingKind)k) {
    case GT_LIST:    return "LIST";
    case GT_GFX:     return "GFX";
    case GT_MS:      return "MS";
    case GT_CS:      return "CS";
    case GT_EI_CHK:  return "EI_CHK";
    case GT_EI_GFX:  return "EI_GFX";
    case GT_EI_MS:   return "EI_MS";
    case GT_EI_CS:   return "EI_CS";
    case GT_FSR:     return "FSR";
    case GT_TWIN:    return "TWIN";
    case GT_BARRIER: return "BARRIER";
    default:         return "?";
    }
}

static const char* queue_name(u8 list_type) {
    return list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "COMPUTE" : "DIRECT";
}

void gpu_timings_set_path(const wchar_t* path) {
    if (!path || !path[0])
        return;
    str_copy_w(g_gt.path, MAX_PATH, path);
    g_gt.enabled = true;
    char narrow[MAX_PATH];
    str_to_narrow(narrow, sizeof(narrow), path);
    LOG_I("gpu", "gpu timings enabled: output path %s", narrow);
}

void gpu_timings_schedule(u32 seconds) {
    g_gt.scheduled_seconds = seconds;
}

bool gpu_timings_enabled() {
    return g_gt.enabled;
}

static bool ensure_ready() {
    if (g_gt.init_tried)
        return g_gt.ready;
    g_gt.init_tried = true;
    ID3D12Device13* device = gpu_device();
    if (!device)
        return false;
    g_gt.device = device;

    D3D12_QUERY_HEAP_DESC hd = {};
    hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    hd.Count = GT_MAX_SLOTS;
    hd.NodeMask = 0;
    if (FAILED(device->CreateQueryHeap(&hd, IID_PPV_ARGS(&g_gt.heap)))) {
        LOG_E("gpu", "gpu timings: CreateQueryHeap(%u) failed", GT_MAX_SLOTS);
        return false;
    }

    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_READBACK, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                                D3D12_MEMORY_POOL_UNKNOWN, 0, 0};
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (u64)GT_MAX_SLOTS * sizeof(u64);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                               nullptr, IID_PPV_ARGS(&g_gt.readback)))) {
        LOG_E("gpu", "gpu timings: readback buffer allocation failed");
        return false;
    }

    void* mapped = nullptr;
    D3D12_RANGE read_range = {0, (SIZE_T)((u64)GT_MAX_SLOTS * sizeof(u64))};
    if (FAILED(g_gt.readback->Map(0, &read_range, &mapped)) || !mapped) {
        LOG_E("gpu", "gpu timings: readback Map failed");
        return false;
    }
    g_gt.ticks_cpu = (const u64*)mapped;
    g_gt.spans = (GtSpan*)calloc(GT_MAX_SPANS, sizeof(GtSpan));
    if (!g_gt.spans) {
        LOG_E("gpu", "gpu timings: span table allocation failed");
        return false;
    }
    g_gt.ready = true;
    return true;
}

// --- analysis helpers --------------------------------------------------------------------------------

struct Interval {
    u64 a;
    u64 b;
};

static int cmp_interval(const void* pa, const void* pb) {
    const Interval* x = (const Interval*)pa;
    const Interval* y = (const Interval*)pb;
    if (x->a < y->a)
        return -1;
    if (x->a > y->a)
        return 1;
    if (x->b < y->b)
        return -1;
    if (x->b > y->b)
        return 1;
    return 0;
}

static u64 merged_union_ticks(Interval* ivs, u32 count) {
    if (!count)
        return 0;
    qsort(ivs, count, sizeof(Interval), cmp_interval);
    u64 total = 0;
    u64 cur_a = ivs[0].a;
    u64 cur_b = ivs[0].b;
    for (u32 i = 1; i < count; i++) {
        if (ivs[i].a <= cur_b) {
            if (ivs[i].b > cur_b)
                cur_b = ivs[i].b;
        } else {
            total += cur_b - cur_a;
            cur_a = ivs[i].a;
            cur_b = ivs[i].b;
        }
    }
    total += cur_b - cur_a;
    return total;
}

struct ExecSpan {
    u64 t0;
    u64 t1;
    u64 dur;
    u8 kind;
    u8 list_type;
    u32 arg0;
    u32 arg1;
    u32 arg2;
    u64 prog0;
    u64 prog1;
};

static int cmp_exec_dur_desc(const void* pa, const void* pb) {
    const ExecSpan* x = (const ExecSpan*)pa;
    const ExecSpan* y = (const ExecSpan*)pb;
    if (x->dur > y->dur)
        return -1;
    if (x->dur < y->dur)
        return 1;
    return 0;
}

struct PipeAgg {
    u8 list_type;
    u8 kind;
    u64 prog0;
    u64 prog1;
    u32 calls;
    u64 sum_ticks;
    u64 union_ticks;
    u64 max_ticks;
    u64 total_arg0;
    u32 iv_offset;
    u32 iv_count;
};

static int cmp_exec_by_pipe(const void* pa, const void* pb) {
    const ExecSpan* x = (const ExecSpan*)pa;
    const ExecSpan* y = (const ExecSpan*)pb;
    if (x->list_type != y->list_type)
        return x->list_type < y->list_type ? -1 : 1;
    if (x->kind != y->kind)
        return x->kind < y->kind ? -1 : 1;
    if (x->prog0 != y->prog0)
        return x->prog0 < y->prog0 ? -1 : 1;
    if (x->prog1 != y->prog1)
        return x->prog1 < y->prog1 ? -1 : 1;
    if (x->t0 != y->t0)
        return x->t0 < y->t0 ? -1 : 1;
    return 0;
}

static int cmp_pipe_union_desc(const void* pa, const void* pb) {
    const PipeAgg* x = (const PipeAgg*)pa;
    const PipeAgg* y = (const PipeAgg*)pb;
    if (x->union_ticks > y->union_ticks)
        return -1;
    if (x->union_ticks < y->union_ticks)
        return 1;
    if (x->sum_ticks > y->sum_ticks)
        return -1;
    if (x->sum_ticks < y->sum_ticks)
        return 1;
    return 0;
}

static bool resolve_queries(u32 span_count, u64* out_freq) {
    *out_freq = 0;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE ev = nullptr;
    bool ok = false;

    if (FAILED(g_gt.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))))
        goto done;
    if (FAILED(queue->GetTimestampFrequency(out_freq)) || !*out_freq) {
        u64 g_t = 0, c_t = 0;
        gpu_clock_calibration(&g_t, out_freq, &c_t);
    }
    if (!*out_freq)
        goto done;
    if (FAILED(g_gt.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))))
        goto done;
    if (FAILED(g_gt.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr,
                                              IID_PPV_ARGS(&list))))
        goto done;
    if (FAILED(g_gt.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        goto done;
    ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev)
        goto done;

    // Resolve contiguous runs of ready, balanced [2*i, 2*i+1] spans in bulk.
    {
        u32 i = 0;
        while (i < span_count) {
            while (i < span_count && !(g_gt.spans[i].ready && g_gt.spans[i].end_slot == g_gt.spans[i].start_slot + 1))
                i++;
            if (i >= span_count)
                break;
            u32 run_start = i;
            while (i < span_count && g_gt.spans[i].ready && g_gt.spans[i].end_slot == g_gt.spans[i].start_slot + 1)
                i++;
            u32 slot_start = run_start * 2u;
            u32 slot_count = (i - run_start) * 2u;
            list->ResolveQueryData(g_gt.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot_start, slot_count, g_gt.readback,
                                   (u64)slot_start * sizeof(u64));
        }
    }

    if (FAILED(list->Close()))
        goto done;
    {
        ID3D12CommandList* cl = list;
        queue->ExecuteCommandLists(1, &cl);
        if (FAILED(queue->Signal(fence, 1)))
            goto done;
        if (FAILED(fence->SetEventOnCompletion(1, ev)))
            goto done;
        ok = WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0;
    }

done:
    if (ev)
        CloseHandle(ev);
    if (fence)
        fence->Release();
    if (list)
        list->Release();
    if (alloc)
        alloc->Release();
    if (queue)
        queue->Release();
    return ok;
}

static DWORD WINAPI write_report(void*) {
    // Give recording threads time to finish and submit the armed frame, then wait for all GPU queues.
    Sleep(1000);
    GpuRetirePoint pt;
    gpu_retire_point(&pt);
    DWORD wait_start = GetTickCount();
    while (!gpu_retire_point_reached(pt) && GetTickCount() - wait_start < GT_DRAIN_MS)
        Sleep(25);
    MemoryBarrier();

    u32 recorded = (u32)g_gt.count;
    if (recorded > GT_MAX_SPANS)
        recorded = GT_MAX_SPANS;

    u64 freq = 0;
    if (!resolve_queries(recorded, &freq) || !freq) {
        LOG_E("gpu", "gpu timings: failed to resolve timestamp queries (recorded=%u)", recorded);
        InterlockedExchange(&g_gt.state, GT_IDLE);
        return 0;
    }

    const f64 ticks_to_ms = 1000.0 / (f64)freq;
    const f64 ticks_to_us = 1000000.0 / (f64)freq;

    ExecSpan* execs = (ExecSpan*)malloc((usize)(recorded ? recorded : 1) * sizeof(ExecSpan));
    Interval* iv_buf = (Interval*)malloc((usize)(recorded ? recorded : 1) * sizeof(Interval));
    if (!execs || !iv_buf) {
        free(execs);
        free(iv_buf);
        LOG_E("gpu", "gpu timings: out of memory analyzing %u spans", recorded);
        InterlockedExchange(&g_gt.state, GT_IDLE);
        return 0;
    }

    u32 valid = 0;
    u32 unexec = 0;
    for (u32 i = 0; i < recorded; i++) {
        const GtSpan& s = g_gt.spans[i];
        if (!s.ready || s.end_slot != s.start_slot + 1) {
            unexec++;
            continue;
        }
        u64 t0 = g_gt.ticks_cpu[s.start_slot];
        u64 t1 = g_gt.ticks_cpu[s.end_slot];
        if (!t0 || !t1 || t1 < t0 || (t1 - t0) > freq * 5ull) {
            unexec++;
            continue;
        }
        ExecSpan& e = execs[valid++];
        e.t0 = t0;
        e.t1 = t1;
        e.dur = t1 - t0;
        e.kind = s.kind;
        e.list_type = s.list_type;
        e.arg0 = s.arg0;
        e.arg1 = s.arg1;
        e.arg2 = s.arg2;
        e.prog0 = s.prog0;
        e.prog1 = s.prog1;
    }

    FILE* f = _wfopen(g_gt.path, L"w");
    if (!f) {
        char narrow[MAX_PATH];
        str_to_narrow(narrow, sizeof(narrow), g_gt.path);
        LOG_E("gpu", "gpu timings: cannot open %s for writing", narrow);
        free(execs);
        free(iv_buf);
        InterlockedExchange(&g_gt.state, GT_IDLE);
        return 0;
    }

    fprintf(f, "=== SLUDGEMU HARDWARE GPU TIMESTAMP REPORT ===\n");
    fprintf(f, "timestamp_freq_hz=%llu recorded_spans=%u valid_spans=%u unexecuted_or_invalid=%u\n\n",
            (unsigned long long)freq, recorded, valid, unexec);

    // 1. Per-queue summary
    u64 direct_min_t0 = UINT64_MAX;
    u64 direct_max_t1 = 0;
    const u8 qtypes[2] = {(u8)D3D12_COMMAND_LIST_TYPE_DIRECT, (u8)D3D12_COMMAND_LIST_TYPE_COMPUTE};
    fprintf(f, "=== 1. PER-QUEUE GPU TIME ===\n");
    for (u32 qi = 0; qi < 2; qi++) {
        u8 qt = qtypes[qi];
        u64 min_t0 = UINT64_MAX, max_t1 = 0;
        u32 n_work = 0, n_list = 0;
        for (u32 i = 0; i < valid; i++) {
            if (execs[i].list_type != qt)
                continue;
            if (execs[i].t0 < min_t0)
                min_t0 = execs[i].t0;
            if (execs[i].t1 > max_t1)
                max_t1 = execs[i].t1;
            if (execs[i].kind != GT_LIST)
                iv_buf[n_work++] = {execs[i].t0, execs[i].t1};
        }
        u64 union_work = merged_union_ticks(iv_buf, n_work);
        for (u32 i = 0; i < valid; i++) {
            if (execs[i].list_type == qt && execs[i].kind == GT_LIST)
                iv_buf[n_list++] = {execs[i].t0, execs[i].t1};
        }
        u64 union_list = merged_union_ticks(iv_buf, n_list);
        f64 wall_ms = (min_t0 < max_t1) ? (f64)(max_t1 - min_t0) * ticks_to_ms : 0.0;
        f64 u_work_ms = (f64)union_work * ticks_to_ms;
        f64 u_list_ms = (f64)union_list * ticks_to_ms;
        fprintf(f, "  %-7s: wall_span=%7.2f ms | union_work=%7.2f ms (%u spans) | union_list=%7.2f ms (%u lists)\n",
                queue_name(qt), wall_ms, u_work_ms, n_work, u_list_ms, n_list);
        LOG_I("gpu", "gpu timings [%s]: wall=%.2f ms, union_work=%.2f ms (%u), union_list=%.2f ms (%u)",
              queue_name(qt), wall_ms, u_work_ms, n_work, u_list_ms, n_list);
        if (qt == D3D12_COMMAND_LIST_TYPE_DIRECT) {
            direct_min_t0 = min_t0;
            direct_max_t1 = max_t1;
        }
    }

    // 2. Category breakdown per queue
    fprintf(f, "\n=== 2. CATEGORY BREAKDOWN (PER QUEUE) ===\n");
    fprintf(f, "  %-7s %-8s %7s %10s %10s %9s %9s\n", "Queue", "Kind", "Count", "Union_ms", "Sum_ms", "Avg_us",
            "Max_us");
    for (u32 qi = 0; qi < 2; qi++) {
        u8 qt = qtypes[qi];
        for (u8 k = 0; k < GT_KIND_COUNT; k++) {
            u32 cnt = 0;
            u64 sum_t = 0, max_t = 0;
            for (u32 i = 0; i < valid; i++) {
                if (execs[i].list_type == qt && execs[i].kind == k) {
                    iv_buf[cnt++] = {execs[i].t0, execs[i].t1};
                    sum_t += execs[i].dur;
                    if (execs[i].dur > max_t)
                        max_t = execs[i].dur;
                }
            }
            if (!cnt)
                continue;
            u64 u_t = merged_union_ticks(iv_buf, cnt);
            fprintf(f, "  %-7s %-8s %7u %10.3f %10.3f %9.2f %9.2f\n", queue_name(qt), kind_name(k), cnt,
                    (f64)u_t * ticks_to_ms, (f64)sum_t * ticks_to_ms, ((f64)sum_t * ticks_to_us) / (f64)cnt,
                    (f64)max_t * ticks_to_us);
            LOG_I("gpu", "gpu timings cat [%s %-7s]: cnt=%u union=%.2f ms sum=%.2f ms max=%.1f us",
                  queue_name(qt), kind_name(k), cnt, (f64)u_t * ticks_to_ms, (f64)sum_t * ticks_to_ms,
                  (f64)max_t * ticks_to_us);
        }
    }

    // 3. Top 40 Pipelines (non-LIST) sorted by union_ms
    ExecSpan* work_copy = (ExecSpan*)malloc((usize)(valid ? valid : 1) * sizeof(ExecSpan));
    u32 work_n = 0;
    if (work_copy) {
        for (u32 i = 0; i < valid; i++) {
            if (execs[i].kind != GT_LIST)
                work_copy[work_n++] = execs[i];
        }
        qsort(work_copy, work_n, sizeof(ExecSpan), cmp_exec_by_pipe);

        PipeAgg* aggs = (PipeAgg*)malloc((usize)(work_n ? work_n : 1) * sizeof(PipeAgg));
        u32 agg_n = 0;
        if (aggs) {
            u32 idx = 0;
            while (idx < work_n) {
                u32 start = idx;
                u8 lt = work_copy[idx].list_type;
                u8 kd = work_copy[idx].kind;
                u64 p0 = work_copy[idx].prog0;
                u64 p1 = work_copy[idx].prog1;
                u64 sum_t = 0, max_t = 0, tot_a0 = 0;
                u32 cnt = 0;
                while (idx < work_n && work_copy[idx].list_type == lt && work_copy[idx].kind == kd &&
                       work_copy[idx].prog0 == p0 && work_copy[idx].prog1 == p1) {
                    iv_buf[cnt++] = {work_copy[idx].t0, work_copy[idx].t1};
                    sum_t += work_copy[idx].dur;
                    if (work_copy[idx].dur > max_t)
                        max_t = work_copy[idx].dur;
                    tot_a0 += work_copy[idx].arg0;
                    idx++;
                }
                PipeAgg& a = aggs[agg_n++];
                a.list_type = lt;
                a.kind = kd;
                a.prog0 = p0;
                a.prog1 = p1;
                a.calls = cnt;
                a.sum_ticks = sum_t;
                a.union_ticks = merged_union_ticks(iv_buf, cnt);
                a.max_ticks = max_t;
                a.total_arg0 = tot_a0;
                a.iv_offset = start;
                a.iv_count = cnt;
            }
            qsort(aggs, agg_n, sizeof(PipeAgg), cmp_pipe_union_desc);

            fprintf(f, "\n=== 3. TOP 40 PIPELINES / OPERATIONS (BY UNION GPU MS) ===\n");
            fprintf(f, "  %3s %-7s %-7s %-16s %-16s %6s %9s %9s %8s %9s %12s\n", "#", "Queue", "Kind",
                    "Prog0", "Prog1", "Calls", "Union_ms", "Sum_ms", "Avg_us", "Max_us", "SumArg0");
            u32 show = agg_n < 40u ? agg_n : 40u;
            for (u32 r = 0; r < show; r++) {
                const PipeAgg& a = aggs[r];
                fprintf(f, "  %3u %-7s %-7s %016llx %016llx %6u %9.3f %9.3f %8.1f %9.1f %12llu\n", r + 1,
                        queue_name(a.list_type), kind_name(a.kind), (unsigned long long)a.prog0,
                        (unsigned long long)a.prog1, a.calls, (f64)a.union_ticks * ticks_to_ms,
                        (f64)a.sum_ticks * ticks_to_ms, ((f64)a.sum_ticks * ticks_to_us) / (f64)a.calls,
                        (f64)a.max_ticks * ticks_to_us, (unsigned long long)a.total_arg0);
                if (r < 15u) {
                    LOG_I("gpu", "gpu timings #%02u [%s %-6s] %016llx %016llx calls=%u union=%.2f ms sum=%.2f ms max=%.1f us",
                          r + 1, queue_name(a.list_type), kind_name(a.kind), (unsigned long long)a.prog0,
                          (unsigned long long)a.prog1, a.calls, (f64)a.union_ticks * ticks_to_ms,
                          (f64)a.sum_ticks * ticks_to_ms, (f64)a.max_ticks * ticks_to_us);
                }
            }
            free(aggs);
        }

        // 4. Top 25 single longest individual spans (non-LIST)
        qsort(work_copy, work_n, sizeof(ExecSpan), cmp_exec_dur_desc);
        fprintf(f, "\n=== 4. TOP 25 SINGLE LONGEST INDIVIDUAL SPANS (NON-LIST) ===\n");
        fprintf(f, "  %3s %9s %9s %-7s %-7s %-16s %-16s %s\n", "#", "Off_ms", "Dur_ms", "Queue", "Kind",
                "Prog0", "Prog1", "Args");
        u32 show_s = work_n < 25u ? work_n : 25u;
        for (u32 r = 0; r < show_s; r++) {
            const ExecSpan& e = work_copy[r];
            f64 off_ms = (direct_min_t0 != UINT64_MAX && e.t0 >= direct_min_t0)
                             ? (f64)(e.t0 - direct_min_t0) * ticks_to_ms
                             : 0.0;
            fprintf(f, "  %3u %9.2f %9.3f %-7s %-7s %016llx %016llx %ux%ux%u\n", r + 1, off_ms,
                    (f64)e.dur * ticks_to_ms, queue_name(e.list_type), kind_name(e.kind),
                    (unsigned long long)e.prog0, (unsigned long long)e.prog1, e.arg0, e.arg1, e.arg2);
        }

        // 5. 5-ms timeline buckets on DIRECT queue
        if (direct_min_t0 < direct_max_t1) {
            f64 total_wall = (f64)(direct_max_t1 - direct_min_t0) * ticks_to_ms;
            u32 buckets = (u32)(total_wall / 5.0) + 1u;
            if (buckets > 60u)
                buckets = 60u;
            u64 bucket_ticks = (u64)((f64)freq * 0.005);
            fprintf(f, "\n=== 5. DIRECT QUEUE 5-MS TIMELINE BUCKETS ===\n");
            fprintf(f, "  %11s %8s %7s  %s\n", "Window_ms", "Busy_ms", "Spans", "Dominant (kind prog0 prog1)");
            for (u32 b = 0; b < buckets; b++) {
                u64 bs = direct_min_t0 + (u64)b * bucket_ticks;
                u64 be = bs + bucket_ticks;
                u32 bn = 0;
                u64 best_dur = 0;
                u8 best_k = 0;
                u64 best_p0 = 0, best_p1 = 0;
                for (u32 i = 0; i < work_n; i++) {
                    const ExecSpan& e = work_copy[i];
                    if (e.list_type != D3D12_COMMAND_LIST_TYPE_DIRECT)
                        continue;
                    if (e.t1 <= bs || e.t0 >= be)
                        continue;
                    u64 ca = e.t0 > bs ? e.t0 : bs;
                    u64 cb = e.t1 < be ? e.t1 : be;
                    if (cb > ca) {
                        iv_buf[bn++] = {ca, cb};
                        if (cb - ca > best_dur) {
                            best_dur = cb - ca;
                            best_k = e.kind;
                            best_p0 = e.prog0;
                            best_p1 = e.prog1;
                        }
                    }
                }
                u64 busy = merged_union_ticks(iv_buf, bn);
                fprintf(f, "  %4u..%-4u ms %8.2f %7u  %-7s %016llx %016llx (%.2f ms)\n", b * 5u, (b + 1u) * 5u,
                        (f64)busy * ticks_to_ms, bn, bn ? kind_name(best_k) : "-", (unsigned long long)best_p0,
                        (unsigned long long)best_p1, (f64)best_dur * ticks_to_ms);
            }
        }
        free(work_copy);
    }

    gpu_window_dump_residency(f);
    if (g_gt.extra_dump)
        g_gt.extra_dump(f);

    fclose(f);
    char narrow[MAX_PATH];
    str_to_narrow(narrow, sizeof(narrow), g_gt.path);
    LOG_I("gpu", "gpu timings: report written to %s (%u valid / %u recorded spans)", narrow, valid, recorded);

    free(execs);
    free(iv_buf);
    InterlockedExchange(&g_gt.state, GT_IDLE);
    return 0;
}

// --- runtime entry points ----------------------------------------------------------------------------

void gpu_timings_present() {
    if (!g_gt.enabled)
        return;
    if (g_gt.scheduled_seconds && !g_gt.scheduled_ms) {
        g_gt.scheduled_ms = GetTickCount64() + (u64)g_gt.scheduled_seconds * 1000ull;
        g_gt.scheduled_seconds = 0;
    }
    if (g_gt.state == GT_IDLE && g_gt.scheduled_ms && GetTickCount64() >= g_gt.scheduled_ms) {
        g_gt.scheduled_ms = 0;
        if (!ensure_ready())
            return;
        InterlockedExchange(&g_gt.count, 0);
        g_gt.presents = 0;
        memset(g_gt.spans, 0, GT_MAX_SPANS * sizeof(GtSpan));
        InterlockedExchange(&g_gt.state, GT_ARMED);
        InterlockedExchange(&g_gpu_timings_armed, 1);
        LOG_I("gpu", "gpu timings: recording timestamps of the next frame");
        return;
    }
    if (g_gt.state == GT_ARMED) {
        g_gt.presents++;
        if (g_gt.presents >= 2u) {
            InterlockedExchange(&g_gpu_timings_armed, 0);
            if (InterlockedCompareExchange(&g_gt.state, GT_WRITING, GT_ARMED) == GT_ARMED) {
                HANDLE t = CreateThread(nullptr, 0, write_report, nullptr, 0, nullptr);
                if (t)
                    CloseHandle(t);
                else
                    InterlockedExchange(&g_gt.state, GT_IDLE);
            }
        }
    }
}

u32 gpu_timings_begin(ID3D12GraphicsCommandList* list, D3D12_COMMAND_LIST_TYPE list_type,
                      GpuTimingKind kind, u64 prog0, u64 prog1, u32 arg0, u32 arg1, u32 arg2) {
    if (!g_gpu_timings_armed || !list || !g_gt.heap)
        return GPU_TIMING_INVALID;
    if (list_type != D3D12_COMMAND_LIST_TYPE_DIRECT && list_type != D3D12_COMMAND_LIST_TYPE_COMPUTE)
        return GPU_TIMING_INVALID;
    u32 i = (u32)(InterlockedIncrement(&g_gt.count) - 1);
    if (i >= GT_MAX_SPANS)
        return GPU_TIMING_INVALID;
    GtSpan& s = g_gt.spans[i];
    s.ready = 0;
    s.start_slot = i * 2u;
    s.end_slot = UINT32_MAX;
    s.kind = (u8)kind;
    s.list_type = (u8)list_type;
    s.arg0 = arg0;
    s.arg1 = arg1;
    s.arg2 = arg2;
    s.prog0 = prog0;
    s.prog1 = prog1;
    list->EndQuery(g_gt.heap, D3D12_QUERY_TYPE_TIMESTAMP, i * 2u);
    return i + 1u;
}

void gpu_timings_end(ID3D12GraphicsCommandList* list, u32 handle) {
    if (!handle || handle > GT_MAX_SPANS || !list || !g_gt.heap)
        return;
    u32 i = handle - 1u;
    list->EndQuery(g_gt.heap, D3D12_QUERY_TYPE_TIMESTAMP, i * 2u + 1u);
    g_gt.spans[i].end_slot = i * 2u + 1u;
    MemoryBarrier();
    InterlockedExchange(&g_gt.spans[i].ready, 1);
}
