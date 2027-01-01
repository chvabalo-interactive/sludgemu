#pragma once

#include <atomic>

#include "common/types.h"

// Workers publish completions before going idle so a compile entirely between presents still shows.
struct ShaderActivity {
    std::atomic<u32> active{0}, completed{0};
};
inline ShaderActivity shader_activity;

struct ShaderCompileScope {
    explicit ShaderCompileScope(bool compiling = true) : enabled(compiling) {
        if (enabled)
            shader_activity.active.fetch_add(1, std::memory_order_relaxed);
    }
    ~ShaderCompileScope() {
        if (!enabled)
            return;
        shader_activity.completed.fetch_add(1, std::memory_order_relaxed);
        shader_activity.active.fetch_sub(1, std::memory_order_release);
    }
    ShaderCompileScope(const ShaderCompileScope&) = delete;
    ShaderCompileScope& operator=(const ShaderCompileScope&) = delete;

private:
    const bool enabled;
};

// Presenter-owned. Start the hold when a completion is seen, not when the worker finished:
// a blocked presenter may not have had a chance to draw for the whole duration of the hitch.
struct ShaderNotice {
    u32 active = 0, seen = 0;
    u64 until_ms = 0;

    bool update(u32 running, u32 completed, u64 now_ms) {
        active = running;
        if (completed != seen) {
            seen = completed;
            until_ms = now_ms + 750;
        }
        return active || now_ms < until_ms;
    }
};
