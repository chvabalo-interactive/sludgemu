#pragma once

#include <string.h>

#include "hle/hle.h"
#include "hle/xgameruntime/runtime_api.h"
#include "hle/xgameruntime/task_queue.h"

extern const RuntimeApi g_runtime_api_XTaskQueue;

// Unit tests link the real implementation tables, not hle.cpp (which pulls in every HLE module).
// Resolve by the same exported name as the production dispatcher.
template <typename Fn> static Fn host_override(const HleExport* table, u32 count, const char* name) {
    for (u32 i = 0; i < count; ++i) {
        if (table[i].name && strcmp(table[i].name, name) == 0)
            return (Fn)table[i].fn;
    }
    return nullptr;
}

// Exercise the guest-facing ABI, including slots which aren't contiguous in the method table.
template <typename Fn> static Fn runtime_method(const RuntimeApi& api, u16 slot) {
    for (u32 i = 0; i < api.method_count; ++i) {
        if (api.methods[i].slot == slot)
            return (Fn)api.methods[i].fn;
    }
    return nullptr;
}

template <typename Fn> static Fn xtask_queue(u16 slot) {
    return runtime_method<Fn>(g_runtime_api_XTaskQueue, slot);
}

typedef HRESULT(WINAPI* FnQueueCreate)(RuntimeSelf, u32, u32, TaskQueue**);
typedef bool(WINAPI* FnQueueDispatch)(RuntimeSelf, TaskQueue*, u32, u32);
typedef void(WINAPI* FnQueueClose)(RuntimeSelf, TaskQueue*);
