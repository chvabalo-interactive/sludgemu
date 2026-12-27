#pragma once

#include <windows.h>

#include "common/types.h"

// PIX captures from the next Present through the following Present. It can synchronously snapshot and
// compress resources inside either Present or ExecuteCommandLists, including a faulting CPU thread's
// tile readback. Only those host calls count as debugger time, never the gap between them. The presenter
// lock serializes requests and presents; queue threads only enter/leave driver calls.
struct PixCapture {
    volatile LONG64 until_ms = 0;
    volatile LONG calls = 0;
    u32 presents = 0;

    void requested(u64 deadline_ms) {
        presents = 2;
        InterlockedExchange64(&until_ms, (LONG64)deadline_ms);
    }

    void presented(bool failed) {
        if (presents && (failed || --presents == 0)) {
            presents = 0;
            InterlockedExchange64(&until_ms, 0);
        }
    }

    bool stalled(u64 now_ms) const {
        return calls > 0 && now_ms < (u64)until_ms;
    }
};

inline PixCapture g_pix_capture;

struct PixDriverCall {
    PixCapture* capture;

    explicit PixDriverCall(PixCapture& state) : capture(state.until_ms ? &state : nullptr) {
        if (capture)
            InterlockedIncrement(&capture->calls);
    }
    ~PixDriverCall() {
        if (capture)
            InterlockedDecrement(&capture->calls);
    }
    PixDriverCall(const PixDriverCall&) = delete;
    PixDriverCall& operator=(const PixDriverCall&) = delete;
};
