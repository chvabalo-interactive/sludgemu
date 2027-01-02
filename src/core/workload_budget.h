// Lock-free cooperative CPU workload budget shared between DirectStorage decompression workers,
// speculative pipeline compilation (COMPILE_AHEAD), and background shader translation workers.
// Portable across core counts: derived strictly from logical_processors with guaranteed progress
// (never starves any subsystem).

#pragma once

#include "common/types.h"

enum WorkloadKind : u8 {
    WORKLOAD_DSTORAGE = 0,
    WORKLOAD_URGENT_COMPILE = 1,
    WORKLOAD_AHEAD_COMPILE = 2,
    WORKLOAD_BG_SHADER = 3,
    WORKLOAD_COUNT = 4,
};

// Pure scheduling policy helpers (unit-tested across 4/8/16/32 LP topologies).
u32 workload_budget_dstorage_max_threads(u32 logical_processors);
u32 workload_budget_dstorage_cap(u32 logical_processors, u32 urgent_compiles);
bool workload_budget_ahead_allowed(u32 logical_processors, u32 running_ahead, u32 urgent_compiles,
                                   u32 dstorage_active);
bool workload_budget_bg_shader_allowed(u32 logical_processors, u32 running_bg, u32 urgent_compiles,
                                       u32 dstorage_active);

// Lock-free cache-line-padded active counters.
u32 workload_enter(WorkloadKind kind);
u32 workload_leave(WorkloadKind kind);
u32 workload_active(WorkloadKind kind);

// Waiter tracking so workload_leave only invokes wake callbacks when workers are actually sleeping.
// Callers must increment before re-checking the budget condition (Dekker ordering with workload_leave).
void workload_wait_enter(WorkloadKind kind);
void workload_wait_leave(WorkloadKind kind);
u32 workload_waiters(WorkloadKind kind);

// Optional wake callbacks invoked when urgent or streaming pressure drops, so deferred workers
// resume promptly without polling sleeps.
void workload_set_dstorage_wake(void (*wake)());
void workload_set_compile_wake(void (*wake)());
void workload_set_shader_wake(void (*wake)());
