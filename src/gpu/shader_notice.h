#pragma once

#include <atomic>
#include <mutex>

#include "common/types.h"

// Workers publish completions before going idle so a compile entirely between presents still shows.
struct ShaderActivity {
    std::atomic<u32> active{0}, completed{0};
};
inline ShaderActivity shader_activity;

// Demand and a cache miss can arrive in either order. Serialize both with completion:
// a draw can catch a background build just as the worker finishes it.
struct ShaderDemand {
    bool requested, compiling;

    void request() {
        std::lock_guard guard(lock);
        if (!requested && compiling)
            shader_activity.active.fetch_add(1, std::memory_order_relaxed);
        requested = true;
    }

    void begin() {
        std::lock_guard guard(lock);
        if (requested)
            shader_activity.active.fetch_add(1, std::memory_order_relaxed);
        compiling = true;
    }

    void finish() {
        std::lock_guard guard(lock);
        if (requested && compiling) {
            shader_activity.completed.fetch_add(1, std::memory_order_relaxed);
            shader_activity.active.fetch_sub(1, std::memory_order_release);
        }
        compiling = false;
    }

private:
    inline static std::mutex lock;
};

// Driver callbacks know whether the cache hit; the caller owns the variant a draw can promote.
struct PipelineDemandScope {
    inline static thread_local ShaderDemand* current;
    ShaderDemand* previous;
    ShaderDemand live;

    // D3D11 creates pipelines synchronously at the draw or dispatch.
    PipelineDemandScope() : previous(current), live{true, false} { current = &live; }
    explicit PipelineDemandScope(ShaderDemand& demand) : previous(current) { current = &demand; }
    ~PipelineDemandScope() { current = previous; }
    PipelineDemandScope(const PipelineDemandScope&) = delete;
    PipelineDemandScope& operator=(const PipelineDemandScope&) = delete;
};

struct ShaderCompileScope {
    explicit ShaderCompileScope(bool cold = true) : demand(cold ? PipelineDemandScope::current : nullptr) {
        if (demand)
            demand->begin();
    }
    ~ShaderCompileScope() {
        if (demand)
            demand->finish();
    }
    ShaderCompileScope(const ShaderCompileScope&) = delete;
    ShaderCompileScope& operator=(const ShaderCompileScope&) = delete;

private:
    ShaderDemand* demand;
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
