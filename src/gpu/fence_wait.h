#pragma once
// Fence waits with a deadline: the desktop runtime completes every fence to UINT64_MAX when the device
// is removed, so that value is never a reached submission.

#include <windows.h>
#include <threadpoolapiset.h>

#include <d3d12.h>

#include "common/types.h"

enum class GpuWaitResult { Complete, Timeout, Failed, Removed };

namespace fence_wait_detail {

// The fence still holds the event of a timed-out wait and sets it when the work finishes (or the device
// is removed), so the handle can't be closed then. The pool closes it on the late signal instead, and the
// wait object with it.
inline VOID CALLBACK close_pending_event(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WAIT wait,
                                         TP_WAIT_RESULT) {
    CloseHandle((HANDLE)context);
    CloseThreadpoolWait(wait);
}

inline void close_wait(HANDLE event, PTP_WAIT wait) {
    CloseThreadpoolWait(wait);
    CloseHandle(event);
}

} // namespace fence_wait_detail

// Waits until `fence` reaches `value`, at most until the absolute GetTickCount64 deadline `deadline_ms`
// (0: check without blocking). UINT64_MAX is the removed-device sentinel, not a reached value.
inline GpuWaitResult gpu_fence_wait(ID3D12Fence* fence, u64 value, u64 deadline_ms) {
    if (!fence)
        return GpuWaitResult::Failed;
    u64 completed = fence->GetCompletedValue();
    if (completed == UINT64_MAX)
        return GpuWaitResult::Removed;
    if (completed >= value)
        return GpuWaitResult::Complete;
    if (deadline_ms <= GetTickCount64()) // 0 or an already spent deadline: check only
        return GpuWaitResult::Timeout;

    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event)
        return GpuWaitResult::Failed;
    // Preallocated before the fence can hold the event: a late signal always has a cleanup to go to.
    PTP_WAIT wait = CreateThreadpoolWait(fence_wait_detail::close_pending_event, event, nullptr);
    if (!wait) {
        CloseHandle(event);
        return GpuWaitResult::Failed;
    }
    if (FAILED(fence->SetEventOnCompletion(value, event))) {
        bool removed = fence->GetCompletedValue() == UINT64_MAX;
        fence_wait_detail::close_wait(event, wait);
        return removed ? GpuWaitResult::Removed : GpuWaitResult::Failed;
    }
    u64 now = GetTickCount64();
    u64 left = deadline_ms > now ? deadline_ms - now : 0;
    DWORD wait_ms = left > 0xFFFFFFFEull ? 0xFFFFFFFEul : (DWORD)left;
    DWORD waited = WaitForSingleObject(event, wait_ms);
    if (waited == WAIT_OBJECT_0) {
        completed = fence->GetCompletedValue();
        fence_wait_detail::close_wait(event, wait);
        if (completed == UINT64_MAX)
            return GpuWaitResult::Removed;
        return completed >= value ? GpuWaitResult::Complete : GpuWaitResult::Failed;
    }
    // The fence still holds the event and will set it later; the pool then closes it and its wait, so the
    // handle is neither leaked nor reused while the registration is pending.
    SetThreadpoolWait(wait, event, nullptr);
    return waited == WAIT_FAILED ? GpuWaitResult::Failed : GpuWaitResult::Timeout;
}
