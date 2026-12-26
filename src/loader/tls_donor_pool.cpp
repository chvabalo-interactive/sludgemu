#include "loader/tls_donor_pool.h"

#include <stdio.h>

#include "common/log.h"
#include "common/str.h"

// TEB->ThreadLocalStoragePointer[index]: the calling thread's block for a static TLS slot.
void* TlsDonorPool::block(u32 slot) {
    void** slots = (void**)__readgsqword(0x58);
    return slots ? slots[slot] : nullptr;
}

bool TlsDonorPool::copy_template(u32 slot, u32 capacity, const u8* tmpl, u32 tmpl_size, u32 zero_fill) {
    if (!tls_template_fits(tmpl_size, zero_fill, capacity))
        return false;
    u8* dst = (u8*)block(slot);
    if (!dst)
        return false;
    if (tmpl_size)
        memcpy(dst, tmpl, tmpl_size);
    if (zero_fill)
        memset(dst + tmpl_size, 0, zero_fill);
    return true;
}

void TlsDonorPool::init(const wchar_t* exe_dir, bool large) {
    if (m_dir[0] || !exe_dir || !exe_dir[0])
        return;
    str_copy_w(m_dir, MAX_PATH, exe_dir);

    for (u32 i = 0; i < (large ? k_max_slots : k_max_slots - 1); i++) {
        wchar_t path[MAX_PATH];
        _snwprintf(path, MAX_PATH, L"%s\\sludgemu_tls_donor_%u.dll", m_dir, i);
        path[MAX_PATH - 1] = 0;
        if (GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES)
            break; // staged copies are numbered from 0 with no gaps

        HMODULE donor = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!donor) {
            LOG_E("tls", "could not load TLS donor slot %u (%lu)", i, GetLastError());
            continue;
        }
        // The donor exports its own static slot index and the reserve it has at the block start.
        // A donor built without implicit TLS reports capacity 0 and is no use to us.
        const u32* index = (const u32*)GetProcAddress(donor, "_tls_index");
        typedef u32(__cdecl * CapacityFn)();
        CapacityFn capacity_fn = (CapacityFn)GetProcAddress(donor, "sludge_tls_donor_capacity");
        u32 capacity = capacity_fn ? capacity_fn() : 0;
        if (!index || !capacity) {
            LOG_E("tls", "TLS donor slot %u has no usable implicit TLS reserve", i);
            FreeLibrary(donor);
            continue;
        }
        Donor& d = m_donors[m_count];
        d.module = donor;
        d.slot = *index;
        d.capacity = capacity;
        m_count++;
    }

    if (!m_count) {
        LOG_E("tls", "no TLS donor copies beside the native host (expected sludgemu_tls_donor_0.dll); "
                     "title DLLs with implicit TLS cannot load");
        return;
    }
    LOG_I("tls", "%u TLS donor slot(s) ready, of up to 0x%x bytes", m_count, m_donors[m_count - 1].capacity);
}

bool TlsDonorPool::acquire(u32 tmpl_size, u32 zero_fill, u32* slot, u32* capacity) {
    for (u32 i = 0; i < m_count; i++) {
        Donor& d = m_donors[i];
        if (d.taken || !tls_template_fits(tmpl_size, zero_fill, d.capacity))
            continue;
        d.taken = true;
        *slot = d.slot;
        *capacity = d.capacity;
        return true;
    }
    return false;
}
