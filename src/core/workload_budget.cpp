#include "core/workload_budget.h"

#include <windows.h>

// Cache-line padded active counters to avoid false sharing across worker pools.
struct alignas(64) PaddedCounter {
    volatile LONG value;
};

static PaddedCounter g_active[WORKLOAD_COUNT];
static PaddedCounter g_waiters[WORKLOAD_COUNT];

static void (*volatile g_dstorage_wake)() = nullptr;
static void (*volatile g_compile_wake)() = nullptr;
static void (*volatile g_shader_wake)() = nullptr;

static u32 normalize_lp(u32 lp) {
    return lp ? lp : 4u;
}

u32 workload_budget_dstorage_max_threads(u32 logical_processors) {
    u32 lp = normalize_lp(logical_processors);
    u32 max_t = lp / 2u;
    if (max_t < 2u)
        max_t = 2u;
    if (max_t > 12u)
        max_t = 12u;
    return max_t;
}

u32 workload_budget_dstorage_cap(u32 logical_processors, u32 urgent_compiles) {
    u32 lp = normalize_lp(logical_processors);
    u32 max_t = workload_budget_dstorage_max_threads(lp);
    if (!urgent_compiles)
        return max_t;
    // Smooth step down: leave most decoders running under a single urgent compile; throttle harder at >= 2.
    u32 cap = urgent_compiles == 1u ? ((max_t * 3u + 2u) / 4u) : (lp / 4u);
    if (cap < 2u)
        cap = 2u;
    if (cap > max_t)
        cap = max_t;
    return cap;
}

bool workload_budget_ahead_allowed(u32 logical_processors, u32 running_ahead, u32 urgent_compiles,
                                   u32 dstorage_active) {
    u32 lp = normalize_lp(logical_processors);
    if (running_ahead == 0u && urgent_compiles == 0u)
        return true; // guarantee forward progress whenever no urgent compile is running
    // Full LP budget when no urgent compile is waiting; reserve 2 cores for urgent responsiveness otherwise.
    u32 budget = urgent_compiles ? (lp > 4u ? lp - 2u : 2u) : lp;
    return dstorage_active + urgent_compiles + running_ahead < budget;
}

bool workload_budget_bg_shader_allowed(u32 logical_processors, u32 running_bg, u32 urgent_compiles,
                                       u32 dstorage_active) {
    u32 lp = normalize_lp(logical_processors);
    if (running_bg == 0u)
        return true; // always allow at least one background translation to prevent starvation
    u32 budget = urgent_compiles ? (lp > 4u ? lp - 2u : 2u) : lp;
    return dstorage_active + urgent_compiles + running_bg < budget;
}

u32 workload_enter(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return 0;
    return (u32)InterlockedIncrement(&g_active[kind].value);
}

static u32 dec_clamped(volatile LONG* counter) {
    for (;;) {
        LONG cur = *counter;
        if (cur <= 0)
            return 0u;
        if (InterlockedCompareExchange(counter, cur - 1, cur) == cur)
            return (u32)(cur - 1);
    }
}

u32 workload_leave(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return 0;
    u32 left = dec_clamped(&g_active[kind].value);
    if (kind == WORKLOAD_URGENT_COMPILE) {
        if (left == 0 && g_waiters[WORKLOAD_DSTORAGE].value > 0) {
            if (auto w = g_dstorage_wake)
                w();
        } else if (g_waiters[WORKLOAD_DSTORAGE].value > 0 && left == 1) {
            if (auto w = g_dstorage_wake)
                w(); // smooth cap stepped up from >=2 to 1
        }
        if (g_waiters[WORKLOAD_AHEAD_COMPILE].value > 0) {
            if (auto w = g_compile_wake)
                w();
        }
        if (g_waiters[WORKLOAD_BG_SHADER].value > 0) {
            if (auto w = g_shader_wake)
                w();
        }
    } else if (kind == WORKLOAD_DSTORAGE) {
        if (g_waiters[WORKLOAD_AHEAD_COMPILE].value > 0) {
            if (auto w = g_compile_wake)
                w();
        }
        if (g_waiters[WORKLOAD_BG_SHADER].value > 0) {
            if (auto w = g_shader_wake)
                w();
        }
    }
    return (u32)left;
}

void workload_wait_enter(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return;
    InterlockedIncrement(&g_waiters[kind].value);
}

void workload_wait_leave(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return;
    dec_clamped(&g_waiters[kind].value);
}

u32 workload_waiters(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return 0;
    LONG v = g_waiters[kind].value;
    return v > 0 ? (u32)v : 0u;
}

u32 workload_active(WorkloadKind kind) {
    if ((u32)kind >= WORKLOAD_COUNT)
        return 0;
    LONG v = g_active[kind].value;
    return v > 0 ? (u32)v : 0u;
}

void workload_set_dstorage_wake(void (*wake)()) {
    g_dstorage_wake = wake;
}

void workload_set_compile_wake(void (*wake)()) {
    g_compile_wake = wake;
}

void workload_set_shader_wake(void (*wake)()) {
    g_shader_wake = wake;
}
