#pragma once

#include <windows.h>

#include "common/types.h"

// Static TLS slots for hand-mapped title DLLs (see loader/tls_donor.cpp).
//
// A title DLL that imports console modules is mapped by our loader, which cannot register its TLS
// with the Windows loader. Each such DLL instead borrows the static TLS slot of an ordinary native
// DLL: sludgemu stages copies of the donor DLL beside its executable at build time, and loading one
// copy gives it its own slot (the loader keys modules by path) and per-thread blocks the OS keeps
// allocating for every thread. The title DLL's TLS index is pointed at that slot and its template
// is copied into the block, exactly where the native loader would have put it.
//
// Acquire is only ever called from the loader's lock, so it must not take the loader lock itself:
// the copies are loaded up front by init().
class TlsDonorPool {
public:
    // Enough for the console DLLs a title ships with TLS, and bounded so a malformed image cannot
    // make us load an unbounded number of modules.
    static constexpr u32 k_max_slots = 9;

    // exe_dir: directory holding the native host and the staged sludgemu_tls_donor_<n>.dll copies.
    // Loads the copies now, so later acquires never call the native loader.
    // Every thread has a block of each donor loaded, so the last, large one is only for titles that ask for
    // it.
    void init(const wchar_t* exe_dir, bool large);

    // The first free donor whose reserve holds a template of this size: its static TLS slot and the
    // reserve size the caller may fill.
    bool acquire(u32 tmpl_size, u32 zero_fill, u32* slot, u32* capacity);

    // Copies a title DLL's TLS template into the calling thread's block of `slot`, as the native
    // loader would. False when this thread has no block for that slot.
    static bool copy_template(u32 slot, u32 capacity, const u8* tmpl, u32 tmpl_size, u32 zero_fill);

    // Calling thread's block for a static TLS slot (nullptr when the slot has none here).
    static void* block(u32 slot);

private:
    struct Donor {
        HMODULE module;
        u32 slot;
        u32 capacity;
        bool taken;
    };

    wchar_t m_dir[MAX_PATH] = {};
    Donor m_donors[k_max_slots] = {};
    u32 m_count = 0;
};

// Whether a TLS template plus its zero fill fits in `capacity` bytes without the sum wrapping.
inline bool tls_template_fits(u32 tmpl_size, u32 zero_fill, u32 capacity) {
    return zero_fill <= capacity && tmpl_size <= capacity - zero_fill;
}
