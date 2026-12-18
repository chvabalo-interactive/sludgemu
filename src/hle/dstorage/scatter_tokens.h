#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "common/types.h"

// O(1) opaque token table and bounded per-decoder scratch buffers for scattered-page DirectStorage
// requests (hle/dstorage/dstorage.cpp).
//
// Desktop DirectStorage passes Destination.Memory.Buffer untouched to our custom decompression
// queue when CompressionFormat >= DSTORAGE_CUSTOM_COMPRESSION_0. Handing out unique token pointers
// into a static byte range avoids per-request VirtualAlloc/VirtualFree staging churn on the submit
// thread while letting each decoder thread reuse its own bounded scratch buffer (or copy straight
// from SrcBuffer for uncompressed scattered reads).

#define SCATTER_TOKEN_CAP         4096u
#define DECODER_SCRATCH_HARD_CAP  MiB(4)
#define DECODER_SCRATCH_IDLE_KEEP KiB(256)
#define DECODER_SCRATCH_IDLE_MS   5000u

inline bool scatter_token_index(const void* ptr, const u8* base, u32 cap, u32* out_slot) {
    uintptr_t off = (uintptr_t)ptr - (uintptr_t)base;
    if (off < (uintptr_t)cap) {
        *out_slot = (u32)off;
        return true;
    }
    return false;
}

template <typename T, u32 CAP> struct ScatterTokenTable {
    static_assert(CAP > 0 && CAP <= 65535u, "ScatterTokenTable capacity must fit in u16 slots");

    T* entries;
    u8* occupied;
    u16* active_slots;
    u16* active_pos;
    u16* free_stack;
    u32 allocated;
    u32 capacity;
    u32 free_count;
    u32 active_count;

    bool grow() {
        if (capacity >= CAP)
            return false;
        u32 next = capacity ? capacity * 2u : 64u;
        if (next > CAP)
            next = CAP;
        T* e = (T*)realloc(entries, next * sizeof(T));
        if (!e)
            return false;
        entries = e;
        u8* occ = (u8*)realloc(occupied, next * sizeof(u8));
        if (!occ)
            return false;
        occupied = occ;
        u16* act = (u16*)realloc(active_slots, next * sizeof(u16));
        if (!act)
            return false;
        active_slots = act;
        u16* pos = (u16*)realloc(active_pos, next * sizeof(u16));
        if (!pos)
            return false;
        active_pos = pos;
        u16* stk = (u16*)realloc(free_stack, next * sizeof(u16));
        if (!stk)
            return false;
        free_stack = stk;
        memset(occupied + capacity, 0, (next - capacity) * sizeof(u8));
        capacity = next;
        return true;
    }

    void remove_active_slot(u32 slot) {
        u32 idx = active_pos[slot];
        u32 last_idx = --active_count;
        if (idx != last_idx) {
            u16 moved = active_slots[last_idx];
            active_slots[idx] = moved;
            active_pos[moved] = (u16)idx;
        }
        occupied[slot] = 0;
        free_stack[free_count++] = (u16)slot;
    }

    template <typename DoneFn, typename FreeFn> void reap(DoneFn&& is_done, FreeFn&& on_free) {
        for (u32 i = 0; i < active_count;) {
            u32 slot = active_slots[i];
            if (is_done(entries[slot])) {
                T old = entries[slot];
                remove_active_slot(slot);
                on_free(old);
            } else {
                i++;
            }
        }
    }

    bool alloc(const T& item, u32* out_slot) {
        u32 slot = 0;
        if (free_count) {
            slot = free_stack[--free_count];
        } else {
            if (allocated == capacity && !grow())
                return false;
            slot = allocated++;
        }
        entries[slot] = item;
        occupied[slot] = 1;
        active_pos[slot] = (u16)active_count;
        active_slots[active_count++] = (u16)slot;
        *out_slot = slot;
        return true;
    }

    bool take(u32 slot, T* out) {
        if (slot >= allocated || !occupied[slot])
            return false;
        *out = entries[slot];
        remove_active_slot(slot);
        return true;
    }

    void destroy() {
        free(entries);
        free(occupied);
        free(active_slots);
        free(active_pos);
        free(free_stack);
        memset(this, 0, sizeof(*this));
    }
};

struct DecoderScratch {
    u8* data;
    u64 size;
};

inline u8* decoder_scratch_room(DecoderScratch* s, u64 size) {
    if (size <= s->size)
        return s->data;
    u8* grown = (u8*)realloc(s->data, size);
    if (!grown)
        return nullptr;
    s->data = grown;
    s->size = size;
    return grown;
}

inline void decoder_scratch_trim(DecoderScratch* s, u64 max_keep) {
    if (s->size > max_keep) {
        free(s->data);
        s->data = nullptr;
        s->size = 0;
    }
}
