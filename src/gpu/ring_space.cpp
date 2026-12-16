#include "gpu/ring_space.h"

void ring_space_reset(RingSpace* s, u64 size) {
    s->size = size;
    s->head = 0;
    s->first = s->count = 0;
    s->peak = 0;
    s->takes = 0;
}

void ring_space_move(RingSpace* s, u64 size) {
    u64 carried = ring_space_in_use(s);
    u32 takes = s->takes;
    ring_space_reset(s, size);
    s->peak = carried;
    s->takes = takes;
}

void ring_space_reclaim(RingSpace* s, u64 done) {
    while (s->count && s->uses[s->first].submission && s->uses[s->first].submission <= done) {
        s->first = (s->first + 1) % RING_SPACE_MAX_USES;
        s->count--;
    }
    if (!s->count)
        s->head = 0;
}

// Where `bytes` fit between the head and the oldest region in use, or ~0.
static u64 place(const RingSpace* s, u64 bytes, u64 alignment) {
    if (!s->count)
        return bytes <= s->size ? 0 : ~0ull;
    u64 tail = s->uses[s->first].start;
    u64 start = ALIGN_UP(s->head, alignment);
    if (tail < s->head) { // in use: [tail, head)
        if (start + bytes <= s->size)
            return start;
        return bytes <= tail ? 0 : ~0ull; // wrap around
    }
    return start + bytes <= tail ? start : ~0ull; // in use: [tail, end) and [0, head)
}

bool ring_space_take(RingSpace* s, u64 bytes, u64 alignment, u64* offset) {
    u64 start = place(s, bytes, alignment);
    if (start == ~0ull)
        return false;
    RingSpace::Use* last = s->count ? &s->uses[(s->first + s->count - 1) % RING_SPACE_MAX_USES] : nullptr;
    if (last && !last->submission && start >= last->end) {
        last->end = start + bytes; // the same submission's regions, side by side
    } else if (s->count == RING_SPACE_MAX_USES) {
        return false;
    } else {
        s->uses[(s->first + s->count) % RING_SPACE_MAX_USES] = {start, start + bytes, 0};
        s->count++;
    }
    s->head = start + bytes;
    *offset = start;
    u64 used = ring_space_in_use(s);
    s->peak = used > s->peak ? used : s->peak;
    s->takes++;
    return true;
}

bool ring_space_reuse(RingSpace* s, u64 bytes, u64 alignment, u64* offset) {
    if (bytes > s->size)
        return false;
    // New batch at 0: the previous batch's uses die with its list (queue order), so just clear
    // the use list by hand. Peak/takes/size carry over (ring_space_move would reseed peak from
    // the last batch's in-use alone, losing the interval peak to an immediate shrink).
    s->head = 0;
    s->first = 0;
    s->count = 0;
    return ring_space_take(s, bytes, alignment, offset);
}

void ring_space_submitted(RingSpace* s, u64 number) {
    // The unsubmitted regions are the newest ones.
    for (u32 i = s->count; i > 0; i--) {
        RingSpace::Use& u = s->uses[(s->first + i - 1) % RING_SPACE_MAX_USES];
        if (u.submission)
            break;
        u.submission = number;
    }
}

u64 ring_space_in_use(const RingSpace* s) {
    if (!s->count)
        return 0;
    u64 tail = s->uses[s->first].start;
    return s->head > tail ? s->head - tail : s->size - tail + s->head;
}

u64 ring_space_grown_size(const RingSpace* s, u64 bytes, u64 soft_cap) {
    u64 in_use = ring_space_in_use(s);
    // Wrapped (head at or behind the oldest use, the full ring included): the span also counts
    // alignment padding between in-flight regions, which the replacement buffer does not need.
    // Size it from payload actually in flight instead; the doubling below absorbs future
    // alignment slack. Non-wrapped sizing is unchanged. Slow path only (one failed take).
    if (s->count && s->uses[s->first].start >= s->head) {
        u64 payload = 0;
        for (u32 i = 0; s->count > i; i++) {
            const RingSpace::Use& u = s->uses[(s->first + i) % RING_SPACE_MAX_USES];
            payload += u.end - u.start;
        }
        in_use = payload;
    }
    u64 need = bytes > ~0ull - in_use ? ~0ull : in_use + bytes;
    u64 grown = in_use > (~0ull - bytes) / 2 ? ~0ull : 2 * in_use + bytes;
    if (soft_cap && grown > soft_cap)
        grown = soft_cap;
    return grown > need ? grown : need;
}

u64 ring_space_serial_grown_size(u64 bytes, u64 least, u64 soft_cap) {
    u64 half = bytes >> 1;
    u64 grown = bytes > ~0ull - half ? ~0ull : bytes + half;
    if (soft_cap && grown > soft_cap)
        grown = soft_cap;
    u64 floor = bytes > least ? bytes : least;
    return grown > floor ? grown : floor;
}

u64 ring_space_look(RingSpace* s, u64 least) {
    bool idle = s->takes == 0;
    u64 want = ALIGN_UP(s->peak * 2, MiB(1));
    want = want > least ? want : least;
    bool shrink = s->peak * 4 <= s->size && want < s->size;
    s->peak = ring_space_in_use(s);
    s->takes = 0;
    // Unsubmitted regions hold the ring against both idle release and shrink-replacement:
    // they are always the newest uses (handed out since the last submit), and a recording
    // session that allocated but has not yet submitted (or failed to record/submit) must not
    // have its buffer replaced under it. The hold lasts until the next successful submit
    // stamps them, or the owner shuts the ring down after a recording failure. Submitted-
    // but-unreclaimed regions do not hold it (they live in the retired buffer, ring_space.h).
    if (s->count && s->uses[(s->first + s->count - 1) % RING_SPACE_MAX_USES].submission == 0)
        return 0;
    return idle ? RING_SPACE_IDLE : shrink ? want : 0;
}

u64 ring_space_look_serial(RingSpace* s, u64 least) {
    bool idle = s->takes == 0;
    u64 slack = s->peak >> 2;
    u64 padded = s->peak > ~0ull - slack ? ~0ull : s->peak + slack;
    u64 want = padded > ~0ull - (MiB(1) - 1) ? ~0ull : ALIGN_UP(padded, MiB(1));
    want = want > least ? want : least;
    bool shrink = s->peak <= s->size / 2 && want < s->size;
    s->peak = ring_space_in_use(s);
    s->takes = 0;
    if (s->count && s->uses[(s->first + s->count - 1) % RING_SPACE_MAX_USES].submission == 0)
        return 0;
    return idle ? RING_SPACE_IDLE : shrink ? want : 0;
}
