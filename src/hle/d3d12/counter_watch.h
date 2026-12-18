// Policy state machine for watching title memory counters while GPU work waits on them.
//
// CPU-only counters start with a 4 KiB store trap (zero wakeup latency when clean) and demote to
// lightweight polling if false sharing on the same 4 KiB page causes repeated unchanged traps.
// Counters known to be signaled by a GPU queue use polling directly so cross-queue waits queued
// ahead of their GPU signal do not trigger page-fault and single-step storms on nearby CPU data.

#pragma once

#include <stdint.h>

#include "common/types.h"

#define COUNTER_FALSE_SHARE_LIMIT 16u

enum CounterWatchAction : u8 {
    COUNTER_WATCH_NONE = 0,
    COUNTER_WATCH_ARM_TRAP,
    COUNTER_WATCH_START_POLL,
    COUNTER_WATCH_UNTRAP_AND_POLL,
    COUNTER_WATCH_STOP,
};

struct CounterWatchState {
    bool trapped;
    bool polling;
    u16 false_share_streak;
};

inline CounterWatchAction counter_watch_on_wait(const CounterWatchState* st, bool gpu_signaled, u64 now,
                                                u64 completed, u64 waited) {
    if (completed >= waited || now >= waited)
        return (st->trapped || st->polling) ? COUNTER_WATCH_STOP : COUNTER_WATCH_NONE;
    if (gpu_signaled) {
        if (st->trapped)
            return COUNTER_WATCH_UNTRAP_AND_POLL;
        if (!st->polling)
            return COUNTER_WATCH_START_POLL;
        return COUNTER_WATCH_NONE;
    }
    if (!st->trapped && !st->polling)
        return COUNTER_WATCH_ARM_TRAP;
    return COUNTER_WATCH_NONE;
}

inline CounterWatchAction counter_watch_on_store(CounterWatchState* st, bool gpu_signaled, u64 value,
                                                 u64 completed, u64 waited, bool signaled_cpu) {
    if (signaled_cpu)
        st->false_share_streak = 0;
    else if (st->trapped && st->false_share_streak < UINT16_MAX)
        st->false_share_streak++;
    u64 reached = value > completed ? value : completed;
    if (reached >= waited)
        return (st->trapped || st->polling) ? COUNTER_WATCH_STOP : COUNTER_WATCH_NONE;
    if (st->trapped && (gpu_signaled || st->false_share_streak >= COUNTER_FALSE_SHARE_LIMIT))
        return COUNTER_WATCH_UNTRAP_AND_POLL;
    return COUNTER_WATCH_NONE;
}

inline CounterWatchAction counter_watch_on_gpu_signal(const CounterWatchState* st, u64 completed,
                                                      u64 waited) {
    if (!st->trapped)
        return COUNTER_WATCH_NONE;
    if (completed >= waited)
        return COUNTER_WATCH_STOP;
    return COUNTER_WATCH_UNTRAP_AND_POLL;
}
