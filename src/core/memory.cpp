#include "core/memory.h"

#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "io.h" // _chsize_s for stream recovery truncation (system header)
#include "common/log.h"
#include "common/profile.h"
#include "common/thread_slot.h"
#include "core/memory_internal.h"
#include "core/thread_parking.h"

MemoryState g_mem;

static LONG CALLBACK on_access_fault(EXCEPTION_POINTERS* ep);
static ThreadSlot g_retry_address;
static ThreadSlot g_retry_count;

static inline bool bit_get(const u64* bm, u64 i) {
    return (bm[i >> 6] >> (i & 63)) & 1;
}
static inline void bit_set(u64* bm, u64 i) {
    bm[i >> 6] |= 1ull << (i & 63);
}
static inline void bit_clear(u64* bm, u64 i) {
    bm[i >> 6] &= ~(1ull << (i & 63));
}

// ---------------------------------------------------------------------------------------------
// Fault audit (diagnostics)
//
// Access faults are classified by consumer address and outcome into fixed counters the VEH updates
// with interlocked increments only: no allocation, no blocking lock (the registry is try-locked; a
// contended try counts as OTHER), no logging. mem_audit_report_if_due (at most every 10 s, from the
// memory report path) drains them. Pending-back vs already-backed is distinguished only where
// access_fault already settled it under the range lock: a fault this handler backs/commits is
// PENDING_BACK/LAZY_COMMIT; one the settled page already allows is ALLOWED_RETRY (a race with
// another thread's backing, or a remap). Committed-but-evicted pages never reach this VEH (the OS
// pages them in), so no counter here claims them; that evidence is WrPageIn switch records.
enum MemAuditOutcome : u32 {
    MEM_AUDIT_PENDING_BACK = 0,
    MEM_AUDIT_LAZY_COMMIT = 1,
    MEM_AUDIT_ALLOWED_RETRY = 2,
    MEM_AUDIT_TRACKED = 3,
    MEM_AUDIT_UNCLAIMED = 4,
    MEM_AUDIT_OUTCOME_COUNT = 5,
};

#define MEM_AUDIT_REGISTRY_SLOTS 128
#define MEM_AUDIT_SHARDS         16u
struct MemAuditRange {
    u64 base; // 0 = empty slot
    u64 end;
    u32 kind;
    u64 va_generation; // ownership-history lifetime id of this registration
};
struct alignas(64) MemAuditShard {
    volatile LONG64 cat[MEM_AUDIT_CATEGORY_COUNT];
    volatile LONG64 cat_handled[MEM_AUDIT_CATEGORY_COUNT];
    volatile LONG64 outcome[MEM_AUDIT_OUTCOME_COUNT];
    volatile LONG64 outcome_handled[MEM_AUDIT_OUTCOME_COUNT];
};
static MemAuditRange g_audit_ranges[MEM_AUDIT_REGISTRY_SLOTS];
static u32 g_audit_range_high;
static SRWLOCK g_audit_range_lock = SRWLOCK_INIT;
static MemAuditShard g_audit_shards[MEM_AUDIT_SHARDS];
static volatile LONG64 g_audit_contended;
static volatile LONG64 g_audit_decommit_bytes;
static volatile LONG64 g_audit_decommit_count;
static volatile LONG64 g_audit_release_bytes;
static volatile LONG64 g_audit_release_count;
static volatile long g_audit_reporting;
static volatile u64 g_audit_last_report_ms; // plain read/write race is benign: worst case a skipped or doubled beat
static u64 g_audit_chunk_last_bound[MAX_CHUNKS];
static u64 g_audit_chunk_last_peak[MAX_CHUNKS];
static u64 g_audit_chunk_seen_created[MAX_CHUNKS];
static u32 g_audit_last_chunks;
static u64 g_audit_last_bound;

// ---------------------------------------------------------------------------------------------
// Virtual-address ownership history (diagnostics)
//
// A fixed ring of lifecycle events, oldest overwritten first. Appending claims the next seq with
// one interlocked increment, invalidates the target slot's seq, writes the fields, then publishes
// the new seq last, so readers (lookup/copy/dump, all off the fault path) validate a copied slot by
// re-reading its seq and skip slots a racing append rewrote or is rewriting. The append itself takes
// no lock and allocates nothing: callers in the VEH (lazy commit,
// pending backing) already hold range_lock, and every other caller is an ordinary lifecycle path.
// The clock is anchored at mem_init (before the VEH is installed), so time reads in the handler
// never initialize anything.
struct MemVaSlot {
    volatile u64 seq;
    volatile u64 time_filetime100ns;
    volatile u64 generation;
    volatile u64 base;
    volatile u64 size;
    volatile u32 category;
    volatile u32 action;
    volatile u32 flags;
    volatile long lock; // per-slot publisher try-lock (see mem_va_append); pads slot to 56 B
};
static MemVaSlot g_va_ring[MEM_VA_HISTORY_CAPACITY];
static volatile LONG64 g_va_next_seq;
static volatile LONG64 g_va_next_generation;
static volatile long g_va_clock_state; // 0 uninit, 2 initializing, 1 ready
static u64 g_va_clock_freq;
static u64 g_va_anchor_qpc;
static u64 g_va_anchor_filetime100ns;
static u64 g_va_linear_generation; // lifetime id of the linear-view template reservation
// Incremental streamer state (see mem_va_history_stream_start): producers read the enabled flag
// and the streamed watermark on every append. Disabled costs exactly that one atomic load; the
// flag is only ever set while the streamer thread is alive and writing successfully.
static volatile long g_va_stream_enabled;
static volatile LONG64 g_va_streamed_seq;
static volatile LONG64 g_va_dropped_overflow;
static volatile long g_va_stream_error;
static volatile LONG64 g_va_stream_budget_end; // seq budget of current/last stream session

static void mem_va_clock_init() {
    if (InterlockedCompareExchange(&g_va_clock_state, 2, 0) != 0)
        return;
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    g_va_clock_freq = (u64)freq.QuadPart;
    g_va_anchor_qpc = (u64)now.QuadPart;
    g_va_anchor_filetime100ns = ((u64)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    InterlockedExchange(&g_va_clock_state, 1); // publishes the anchors above
}

u64 mem_va_history_time_now() {
    // Ready since mem_init in every real run; the spin only covers a pre-init registration racing
    // the one initializing thread at startup, before any VEH exists.
    while (InterlockedAdd(&g_va_clock_state, 0) != 1)
        mem_va_clock_init();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    u64 delta = (u64)now.QuadPart >= g_va_anchor_qpc ? (u64)now.QuadPart - g_va_anchor_qpc : 0;
    if (!g_va_clock_freq)
        return g_va_anchor_filetime100ns;
    // Split so no intermediate exceeds u64: whole seconds, then the sub-second remainder.
    u64 seconds = delta / g_va_clock_freq;
    u64 rem = delta % g_va_clock_freq;
    return g_va_anchor_filetime100ns + seconds * 10000000ull + rem * 10000000ull / g_va_clock_freq;
}

static u64 mem_va_next_generation() {
    return (u64)InterlockedIncrement64(&g_va_next_generation);
}

static u32 mem_va_category_from_flags(u32 flags) {
    if (flags & MEM_RANGE_PLACEHOLDER)
        return MEM_VA_CAT_PLACEHOLDER;
    if (flags & MEM_RANGE_SECTION)
        return MEM_VA_CAT_SECTION;
    if (flags & MEM_RANGE_LAZY)
        return MEM_VA_CAT_LAZY;
    return MEM_VA_CAT_VIRTUAL;
}

static void mem_va_append(u64 generation, u64 base, u64 size, u32 category, u32 action, u32 flags) {
    if (!base || !size)
        return;
    u64 seq = (u64)InterlockedIncrement64(&g_va_next_seq);
    bool streaming = InterlockedAdd(&g_va_stream_enabled, 0) != 0;
    if (streaming) {
        // Streaming: never overwrite a slot whose occupant the streamer has not persisted yet.
        // The victim of seq's slot is seq - CAPACITY; while it is past the streamed watermark,
        // drop this append instead (counted, and its seq surfaces as a flagged stream hole).
        // The watermark only advances, so a victim drained by the time of the write below stays
        // drained; a racing producer that claimed a later seq checks the same watermark.
        u64 victim = seq > MEM_VA_HISTORY_CAPACITY ? seq - MEM_VA_HISTORY_CAPACITY : 0;
        if (victim > (u64)InterlockedAdd64(&g_va_streamed_seq, 0)) {
            InterlockedIncrement64(&g_va_dropped_overflow);
            return;
        }
    }
    MemVaSlot& slot = g_va_ring[(seq - 1) % MEM_VA_HISTORY_CAPACITY];
    // Nonblocking per-slot claim: try-lock only, abort (never spin or block in the VEH) when a
    // racing publisher holds this slot. Under the lock, a stale publisher that claimed its seq
    // long ago and was preempted sees the newer occupant seq already published by S+CAPACITY
    // and aborts instead of overwriting it; a live publisher publishes only under the lock, so
    // field writes of two generations can never interleave. An aborted seq is a flagged hole
    // (counted in dropped_overflow while streaming). A holder preempted mid-write merely makes
    // later same-slot publishers abort the same way; it always resumes and unlocks.
    if (InterlockedCompareExchange(&slot.lock, 1, 0) != 0) {
        if (streaming)
            InterlockedIncrement64(&g_va_dropped_overflow);
        return;
    }
    if ((u64)InterlockedAdd64((volatile LONG64*)&slot.seq, 0) > seq) {
        InterlockedExchange(&slot.lock, 0); // a newer generation already owns this slot
        if (streaming)
            InterlockedIncrement64(&g_va_dropped_overflow);
        return;
    }
    // Invalidate before rewriting: a reader copying the slot's previous occupant during wrap
    // either still holds the old seq and rejects on its re-read (the slot now reads 0, then the
    // new seq), or reads here and rejects at its first check. Without this the old seq stays
    // visible while the fields change, and a reader between its two seq checks could accept a
    // torn mix of the old and new events.
    InterlockedExchange64((volatile LONG64*)&slot.seq, 0);
    slot.time_filetime100ns = mem_va_history_time_now();
    slot.generation = generation;
    slot.base = base;
    slot.size = size;
    slot.category = category;
    slot.action = action;
    slot.flags = flags;
    InterlockedExchange64((volatile LONG64*)&slot.seq, (LONG64)seq); // publish last, still locked
    InterlockedExchange(&slot.lock, 0);
}

static u64 mem_va_first_seq() {
    u64 appended = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    if (!appended)
        return 0;
    return appended > MEM_VA_HISTORY_CAPACITY ? appended - MEM_VA_HISTORY_CAPACITY + 1 : 1;
}

static bool mem_va_slot_copy(u64 seq, MemVaEvent* out) {
    if (!seq)
        return false;
    const MemVaSlot& slot = g_va_ring[(seq - 1) % MEM_VA_HISTORY_CAPACITY];
    if (InterlockedAdd64((volatile LONG64*)&slot.seq, 0) != (LONG64)seq)
        return false;
    MemVaEvent ev = {};
    ev.seq = seq;
    ev.time_filetime100ns = slot.time_filetime100ns;
    ev.generation = slot.generation;
    ev.base = slot.base;
    ev.size = slot.size;
    ev.category = slot.category;
    ev.action = slot.action;
    ev.flags = slot.flags;
    MemoryBarrier();
    if (InterlockedAdd64((volatile LONG64*)&slot.seq, 0) != (LONG64)seq)
        return false; // overwritten while copying: torn read, caller skips this seq
    *out = ev;
    return true;
}

static bool mem_va_covers(const MemVaEvent& ev, u64 addr) {
    return addr >= ev.base && addr - ev.base < ev.size;
}

void mem_va_history_info(MemVaHistoryInfo* out) {
    if (!out)
        return;
    u64 appended = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    MemVaEvent ev = {};
    *out = {};
    out->capacity = MEM_VA_HISTORY_CAPACITY;
    out->events_appended = appended;
    out->truncated = appended > MEM_VA_HISTORY_CAPACITY;
    out->streamed_seq = (u64)InterlockedAdd64(&g_va_streamed_seq, 0);
    out->dropped_overflow = (u64)InterlockedAdd64(&g_va_dropped_overflow, 0);
    out->streaming = InterlockedAdd(&g_va_stream_enabled, 0) != 0;
    out->stream_error = InterlockedAdd(&g_va_stream_error, 0) != 0;
    out->stream_budget_end = (u64)InterlockedAdd64(&g_va_stream_budget_end, 0);
    out->stream_truncated = out->stream_budget_end != 0 &&
                            out->streamed_seq >= out->stream_budget_end &&
                            appended >= out->stream_budget_end;
    out->oldest_seq = mem_va_first_seq();
    out->newest_seq = appended;
    // A slot being overwritten right now fails validation; the next retained one is close enough
    // for the truncated-before marker (lookups scan with their own validation anyway).
    for (u64 seq = out->oldest_seq; seq && seq <= appended && seq < out->oldest_seq + 16; seq++)
        if (mem_va_slot_copy(seq, &ev)) {
            out->oldest_time = ev.time_filetime100ns;
            break;
        }
    for (u64 seq = appended, tries = 0; seq && tries < 16; seq--, tries++)
        if (mem_va_slot_copy(seq, &ev)) {
            out->newest_time = ev.time_filetime100ns;
            break;
        }
}

u64 mem_va_history_copy(MemVaEvent* out, u64 capacity, u64* first_seq) {
    if (first_seq)
        *first_seq = 0;
    if (!out || !capacity)
        return 0;
    u64 last = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    u64 first = mem_va_first_seq();
    u64 copied = 0;
    for (u64 seq = first; seq && seq <= last && copied < capacity; seq++) {
        MemVaEvent ev;
        if (!mem_va_slot_copy(seq, &ev))
            continue;
        if (!copied && first_seq)
            *first_seq = ev.seq;
        out[copied++] = ev;
    }
    return copied;
}

bool mem_va_history_lookup(const void* addr, u64 time, MemVaLookup* out) {
    if (!out)
        return false;
    *out = {};
    out->status = MEM_VA_LOOKUP_NONE;
    if (!addr)
        return false;
    u64 at = (u64)addr;
    MemVaHistoryInfo info;
    mem_va_history_info(&info);
    bool have_active = false;
    u64 active_gen = 0, second_gen = 0, candidates = 0;
    MemVaEvent active = {};
    u32 active_state = MEM_VA_RESERVE;
    u64 active_state_time = 0, active_state_seq = 0;
    bool active_orphan = false;
    // A second overlapping lifetime is tracked fully (and promoted when the first releases), so
    // sequential reuse resolves to the later generation while true overlap reports AMBIGUOUS.
    bool have_second = false;
    MemVaEvent second = {};
    u32 second_state = MEM_VA_RESERVE;
    u64 second_state_time = 0, second_state_seq = 0;
    bool second_orphan = false;
    for (u64 seq = info.oldest_seq; seq && seq <= info.newest_seq; seq++) {
        MemVaEvent ev;
        if (!mem_va_slot_copy(seq, &ev) || ev.time_filetime100ns > time)
            continue; // torn slot, or an event after the query instant: not applied
        if (!mem_va_covers(ev, at))
            continue;
        if (ev.action == MEM_VA_RESERVE) {
            if (have_active && !have_second && ev.generation != active_gen) {
                have_second = true;
                second = ev;
                second_gen = ev.generation;
                second_state = MEM_VA_RESERVE;
                second_state_time = ev.time_filetime100ns;
                second_state_seq = ev.seq;
                second_orphan = false;
                candidates++;
                continue;
            }
            if (have_active) {
                candidates++; // a third (or duplicate) overlapping lifetime: counted, not tracked
                continue;
            }
            have_active = true;
            candidates = 1;
            second_gen = 0;
            have_second = false;
            active = ev;
            active_gen = ev.generation;
            active_state = MEM_VA_RESERVE;
            active_state_time = ev.time_filetime100ns;
            active_state_seq = ev.seq;
            active_orphan = false;
        } else if (ev.action == MEM_VA_RELEASE) {
            if (have_active && ev.generation == active_gen) {
                if (have_second) { // promote the overlapping lifetime that is still live
                    active = second;
                    active_gen = second.generation;
                    active_state = second_state;
                    active_state_time = second_state_time;
                    active_state_seq = second_state_seq;
                    active_orphan = second_orphan;
                    have_second = false;
                    second_gen = 0;
                    candidates = candidates > 1 ? candidates - 1 : 1;
                } else {
                    have_active = false;
                    candidates = 0;
                    second_gen = 0;
                }
            } else if (have_second && ev.generation == second.generation) {
                have_second = false;
                second_gen = 0;
                candidates = candidates > 1 ? candidates - 1 : 1;
            } else if (have_active) {
                candidates++;
                if (!second_gen)
                    second_gen = ev.generation;
            }
        } else if (have_active && ev.generation == active_gen) {
            active_state = ev.action;
            active_state_time = ev.time_filetime100ns;
            active_state_seq = ev.seq;
        } else if (!have_active) {
            // Orphan: this lifetime's RESERVE fell out of the ring, but a later in-lifetime event
            // covering the address survived, so the lifetime was live at the query time.
            have_active = true;
            candidates = 1;
            second_gen = 0;
            have_second = false;
            active = ev;
            active_gen = ev.generation;
            active_state = ev.action;
            active_state_time = ev.time_filetime100ns;
            active_state_seq = ev.seq;
            active_orphan = true;
        } else if (have_second && ev.generation == second.generation) {
            second_state = ev.action;
            second_state_time = ev.time_filetime100ns;
            second_state_seq = ev.seq;
        } else {
            candidates++;
            if (!second_gen)
                second_gen = ev.generation;
        }
    }
    if (candidates > 1 && have_active) {
        out->status = MEM_VA_LOOKUP_AMBIGUOUS;
    } else if (have_active) {
        out->status = MEM_VA_LOOKUP_FOUND;
    } else if (info.truncated && info.oldest_time && time < info.oldest_time) {
        out->status = MEM_VA_LOOKUP_TRUNCATED; // the covering reserve may have been overwritten
        return false;
    } else {
        return false; // NONE: no retained lifetime covers the address at that time
    }
    out->category = active.category;
    out->generation = active.generation;
    out->generation2 = second_gen;
    out->base = active.base;
    out->size = active.size;
    out->start_time = active_orphan ? 0 : active.time_filetime100ns;
    out->start_seq = active.seq;
    out->state_action = active_state;
    out->last_time = active_state_time;
    out->last_seq = active_state_seq;
    out->candidates = candidates ? candidates : 1;
    if (active_orphan)
        out->lookup_flags |= MEM_VA_LOOKUP_START_TRUNCATED;
    return true;
}

static const char* const g_va_category_names[MEM_VA_CAT_COUNT] = {
    "other", "chunk_linear", "placeholder", "lazy", "section", "virtual", "d3d_heap", "staging_ring",
};
static const char* const g_va_action_names[MEM_VA_ACTION_COUNT] = {
    "reserve", "commit", "decommit", "release", "map", "unmap", "backed",
};
// Newest seq handed to a completed dump_csv. The gap between it and the next dump's oldest retained
// seq measures events appended after the previous dump and overwritten in the ring before any dump
// could emit them (e.g. a submission stall longer than the ring): those lifetimes are unrecoverable,
// and the dump meta reports the count instead of silently omitting them. Updated only at the end of a
// dump (write_csv rolls it back when its file/replace fails so a failed dump cannot hide that loss).
static volatile LONG64 g_va_last_dump_newest_seq;
// Single-writer guard for write_csv (the audit report is already single-reporter; this keeps two
// direct callers from sharing the temp file). Try-only: a concurrent dump is skipped (false).
static volatile long g_va_dump_writing;

u64 mem_va_history_dump_csv(MemVaHistoryEmit emit, void* ctx) {
    if (!emit)
        return 0;
    // Snapshot instant, captured BEFORE the seq snapshot below: an append excluded from this dump
    // claimed its seq after the snapshot counter read, hence reads its timestamp after this time,
    // so no excluded event hides inside the provable interval [.., snapshot_time]. Queries at/before
    // it may resolve from retained rows even when they postdate the newest retained event; queries
    // after it are unknown to this dump (later appends are counted as events_after_snapshot).
    u64 snapshot_time = mem_va_history_time_now();
    MemVaHistoryInfo info;
    mem_va_history_info(&info);
    u64 prev_dump_newest = (u64)InterlockedAdd64(&g_va_last_dump_newest_seq, 0);
    u64 ring_overwritten = info.newest_seq > info.capacity ? info.newest_seq - info.capacity : 0;
    u64 lost_since_previous_dump =
        info.oldest_seq > prev_dump_newest + 1 ? info.oldest_seq - 1 - prev_dump_newest : 0;
    // The meta header is emitted as two lines, each provably under the 512-byte buffer even with
    // every number at its 20-digit worst case (~250 bytes each): the previous single 256-byte
    // buffer silently truncated the tail (boot_qpc/boot_filetime100ns anchors lost, column
    // header glued onto the meta line) on the real 2026-12-13 dump. Every emit below checks the
    // _snprintf_s result; a truncated line is never emitted half-written.
    char line[512];
    int line_len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                               "# va-history format=1 capacity=%llu events_appended=%llu "
                               "oldest_seq=%llu newest_seq=%llu truncated=%d "
                               "ring_overwritten=%llu lost_since_previous_dump=%llu\n",
                               info.capacity, info.events_appended, info.oldest_seq,
                               info.newest_seq, info.truncated ? 1 : 0, ring_overwritten,
                               lost_since_previous_dump);
    if (line_len >= 0)
        emit(ctx, line);
    else
        emit(ctx, "# va-history-meta-truncated=1\n"); // unreachable by the sizing above; explicit
    line_len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                           "# snapshot_time_filetime100ns=%llu time_unit=filetime100ns "
                           "qpc_freq=%llu boot_qpc=%llu boot_filetime100ns=%llu "
                           "streamed_seq=%llu dropped_overflow=%llu streaming=%d\n",
                           snapshot_time, g_va_clock_freq, g_va_anchor_qpc,
                           g_va_anchor_filetime100ns, info.streamed_seq, info.dropped_overflow,
                           info.streaming ? 1 : 0);
    if (line_len >= 0)
        emit(ctx, line);
    else
        emit(ctx, "# va-history-meta-truncated=1\n"); // unreachable by the sizing above; explicit
    emit(ctx, "seq,time_filetime100ns,generation,base,size,category,action,flags\n");
    u64 emitted = 0, holes = 0, first_emitted = 0, last_emitted = 0;
    for (u64 seq = info.oldest_seq; seq && seq <= info.newest_seq; seq++) {
        MemVaEvent ev;
        if (!mem_va_slot_copy(seq, &ev)) {
            holes++; // overwritten/torn while this dump raced appends: counted, never guessed
            continue;
        }
        line_len = _snprintf_s(line, sizeof(line), _TRUNCATE, "%llu,%llu,%llu,0x%llx,0x%llx,%s,%s,0x%x\n", ev.seq,
                    ev.time_filetime100ns, ev.generation, ev.base, ev.size,
                    ev.category < MEM_VA_CAT_COUNT ? g_va_category_names[ev.category] : "other",
                    ev.action < MEM_VA_ACTION_COUNT ? g_va_action_names[ev.action] : "unknown", ev.flags);
        if (line_len == -1) { holes++; continue; }
        emit(ctx, line);
        if (!emitted)
            first_emitted = ev.seq;
        last_emitted = ev.seq;
        emitted++;
    }
    // Trailer: emitted + holes is exactly the snapshot span [oldest_seq, newest_seq], and
    // events_after_snapshot counts appends that landed during (and are excluded from) this dump.
    u64 newest_at_end = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    u64 after_snapshot = newest_at_end > info.newest_seq ? newest_at_end - info.newest_seq : 0;
    line_len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                "# va-history-end rows_emitted=%llu first_emitted_seq=%llu last_emitted_seq=%llu "
                "holes=%llu events_after_snapshot=%llu newest_seq_at_end=%llu\n",
                emitted, first_emitted, last_emitted, holes, after_snapshot, newest_at_end);
    emit(ctx, line_len == -1 ? "# va-history-end-truncated=1\n" : line);
    InterlockedExchange64(&g_va_last_dump_newest_seq, (LONG64)info.newest_seq);
    return emitted;
}

static void mem_va_dump_line(void* ctx, const char* line) {
    fputs(line, (FILE*)ctx);
}

bool mem_va_history_write_csv(const char* path) {
    if (!path || !path[0])
        return false;
    if (InterlockedCompareExchange(&g_va_dump_writing, 1, 0))
        return false; // another dump is writing: skip rather than share/truncate its temp
    // Write to "<path>.tmp" in the same directory and rename over `path`: a reader (or a crash)
    // sees either the previous complete dump or the new one, never a half-truncated rewrite.
    // Any failure removes the temp and leaves the previous dump byte-for-byte intact.
    char tmp_path[1024];
    bool ok = false;
    bool dumped = false;
    LONG64 prev_dump_newest = InterlockedAdd64(&g_va_last_dump_newest_seq, 0);
    char* tmp = nullptr;
    // Explicit length guard: "<path>.tmp" must fit whole (no silent truncation to a wrong temp).
    if (strlen(path) + 4 >= sizeof(tmp_path)) {
        InterlockedExchange(&g_va_dump_writing, 0);
        return false;
    }
    int tmp_len = _snprintf_s(tmp_path, sizeof(tmp_path), _TRUNCATE, "%s.tmp", path);
    FILE* f = nullptr;
    if (tmp_len >= 0 && fopen_s(&f, tmp_path, "w") == 0 && f) {
        tmp = tmp_path;
        mem_va_history_dump_csv(mem_va_dump_line, f);
        dumped = true;
        bool flushed = !ferror(f) && fflush(f) == 0;
        if (fclose(f) != 0)
            flushed = false;
        f = nullptr;
        if (flushed && MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            ok = true;
    }
    if (!ok) {
        if (tmp)
            remove(tmp); // only a temp this call created; never the destination
        if (dumped)
            InterlockedExchange64(&g_va_last_dump_newest_seq, prev_dump_newest);
    }
    InterlockedExchange(&g_va_dump_writing, 0);
    return ok;
}

// ---------------------------------------------------------------------------------------------
// Incremental VA-history streamer
//
// A background thread drains the ring in bounded batches off the fault path and appends each
// batch to the dump path, closing it with a complete=1 chunk line and flushing before the
// streamed watermark advances (see the header contract). Producers refuse to overwrite slots
// past the watermark, so the stream is a gap-flagged prefix record, never a torn one: a seq
// whose slot does not validate is retried for one poll cycle (a producer may be mid-publish),
// then counted as a hole. Thread-confined state is only touched by the streamer thread while
// it runs; start/stop synchronize through g_va_stream_lock and the thread handle join.
#define MEM_VA_STREAM_BATCH_ROWS 16384
#define MEM_VA_STREAM_POLL_MS 100
#define MEM_VA_STREAM_MAX_SEQ_BUDGET 2000000ull // seqs per session: over 5 min even at the 5,806/s retained-window peak
#define MEM_VA_STREAM_PATH_MAX 1024

static SRWLOCK g_va_stream_lock = SRWLOCK_INIT;
static HANDLE g_va_stream_thread;
static HANDLE g_va_stream_stop_event;
static FILE* g_va_stream_file;
static u64 g_va_stream_watermark;
static u64 g_va_stream_rows_total;
static u64 g_va_stream_holes_total;
static u64 g_va_stream_hole_candidate;
static u64 g_va_stream_hole_candidate_ms;
static char g_va_stream_path[MEM_VA_STREAM_PATH_MAX];
static bool g_va_stream_atexit_registered;

static bool mem_va_stream_write(const char* text) {
    return fputs(text, g_va_stream_file) != EOF && ferror(g_va_stream_file) == 0;
}

static bool mem_va_stream_token_u64(const char* line, const char* key, u64* out) {
    const char* p = strstr(line, key);
    if (p == nullptr)
        return false;
    *out = strtoull(p + strlen(key), nullptr, 10);
    return true;
}

// Recovery scan of an existing stream file: the resume offset is just past the last complete
// chunk line (or just past the column header when no chunk completed), and the clock anchors in
// the header must match this process or the file belongs to another run and is left untouched.
static bool mem_va_stream_scan(FILE* f, bool* anchors_ok, u64* resume_offset, u64* last_complete_seq) {
    *anchors_ok = false;
    *resume_offset = 0;
    *last_complete_seq = 0;
    if (_fseeki64(f, 0, SEEK_SET) != 0)
        return false;
    char buf[1024];
    bool anchors_checked = false;
    while (fgets(buf, sizeof(buf), f) != nullptr) {
        s64 after = _ftelli64(f);
        if (after == -1)
            return false;
        bool terminated = strchr(buf, '\n') != nullptr; // partial final line never resumes
        if (strstr(buf, "boot_qpc=") != nullptr) {
            u64 qpc = 0, ft = 0;
            if (mem_va_stream_token_u64(buf, "boot_qpc=", &qpc) &&
                mem_va_stream_token_u64(buf, "boot_filetime100ns=", &ft)) {
                *anchors_ok = qpc == g_va_anchor_qpc && ft == g_va_anchor_filetime100ns;
                anchors_checked = true;
            }
        }
        if (terminated && strncmp(buf, "seq,time_filetime100ns", 22) == 0)
            *resume_offset = (u64)after;
        if (terminated && strncmp(buf, "# va-history-chunk ", 19) == 0 &&
            strstr(buf, "complete=1") != nullptr) {
            u64 last = 0;
            if (mem_va_stream_token_u64(buf, "last_seq=", &last))
                *last_complete_seq = last;
            *resume_offset = (u64)after;
        }
    }
    if (!anchors_checked)
        *anchors_ok = false;
    return ferror(f) == 0;
}

// Drains one bounded batch: rows are written, then the chunk line, then fflush; only then does
// the watermark (and with it the producers' overwrite guard) advance past the batch. Returns
// true when the watermark advanced. A write failure sets *error and advances nothing: rows
// already written stay uncommitted (no chunk line) for the reader to drop as a torn tail.
static bool mem_va_stream_drain_batch(bool final, bool* error, u64 target_cap) {
    *error = false;
    u64 target = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    if (target_cap != 0 && target > target_cap)
        target = target_cap; // stopped drains run to a bounded target captured at stop time
    u64 budget_end = (u64)InterlockedAdd64(&g_va_stream_budget_end, 0);
    if (budget_end != 0 && target > budget_end)
        target = budget_end; // session seq budget bounds disk growth (explicit truncation)
    if (g_va_stream_watermark >= target)
        return false;
    u64 first = g_va_stream_watermark + 1;
    u64 rows = 0, holes = 0, advanced = g_va_stream_watermark;
    bool hole_confirmed = false;
    u64 now_ms = GetTickCount64();
    char line[512];
    for (u64 seq = first;; seq++) {
        if (rows + holes == MEM_VA_STREAM_BATCH_ROWS)
            break;
        MemVaEvent ev;
        if (mem_va_slot_copy(seq, &ev)) {
            int len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                                  "%llu,%llu,%llu,0x%llx,0x%llx,%s,%s,0x%x\n", ev.seq,
                                  ev.time_filetime100ns, ev.generation, ev.base, ev.size,
                                  ev.category >= MEM_VA_CAT_COUNT
                                      ? "other"
                                      : g_va_category_names[ev.category],
                                  ev.action >= MEM_VA_ACTION_COUNT
                                      ? "unknown"
                                      : g_va_action_names[ev.action],
                                  ev.flags);
            if (len == -1 || !mem_va_stream_write(line)) {
                *error = true;
                break;
            }
            rows++;
            advanced = seq;
        } else {
            // Invalid slot: dropped overflow, overwritten while stalled, or a producer still
            // mid-publish. Only a seq already sighted invalid one poll cycle ago (or a hole
            // confirmed earlier in this batch, or the final pass) may be counted as a hole;
            // anything else stops the batch here and is retried next cycle. This applies to
            // the newest seq too: a dropped tail seq must not wedge the watermark forever.
            bool confirmed = hole_confirmed || final ||
                             (g_va_stream_hole_candidate == seq &&
                              now_ms - g_va_stream_hole_candidate_ms >= MEM_VA_STREAM_POLL_MS);
            if (!confirmed) {
                if (g_va_stream_hole_candidate != seq) {
                    g_va_stream_hole_candidate = seq;
                    g_va_stream_hole_candidate_ms = now_ms;
                }
                break;
            }
            hole_confirmed = true;
            holes++;
            advanced = seq;
        }
        if (seq == target)
            break;
    }
    if (*error || advanced == g_va_stream_watermark)
        return false;
    int len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                          "# va-history-chunk first_seq=%llu last_seq=%llu rows=%llu holes=%llu "
                          "dropped_overflow=%llu complete=1\n",
                          first, advanced, rows, holes,
                          (u64)InterlockedAdd64(&g_va_dropped_overflow, 0));
    if (len == -1 || !mem_va_stream_write(line) || fflush(g_va_stream_file) != 0) {
        *error = true;
        return false;
    }
    g_va_stream_watermark = advanced;
    InterlockedExchange64(&g_va_streamed_seq, (LONG64)advanced);
    g_va_stream_rows_total += rows;
    g_va_stream_holes_total += holes;
    if (g_va_stream_hole_candidate != 0 && advanced >= g_va_stream_hole_candidate)
        g_va_stream_hole_candidate = 0;
    return true;
}

#define MEM_VA_STREAM_CHECKPOINT_MS 1000

// Idle bound: only when the watermark equals the newest seq read after the timestamp was
// captured. Every seq up to that read is persisted or hole-counted in committed chunks, and
// any later seq is claimed after the capture, so its event time is at/after the bound.
static bool mem_va_stream_checkpoint(bool* error) {
    *error = false;
    u64 checkpoint_time = mem_va_history_time_now(); // before the seq read, conservative
    u64 newest = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    if (g_va_stream_watermark != newest)
        return false; // not caught up at the seq read (budget-clamped caught-up excluded
                      // seqs exist past the cap): no idle bound to claim
    char line[512];
    int len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                          "# va-history-chunk first_seq=%llu last_seq=%llu rows=0 holes=0 "
                          "dropped_overflow=%llu checkpoint_time_filetime100ns=%llu complete=1\n",
                          newest + 1, newest,
                          (u64)InterlockedAdd64(&g_va_dropped_overflow, 0), checkpoint_time);
    if (len == -1 || !mem_va_stream_write(line) || fflush(g_va_stream_file) != 0) {
        *error = true;
        return false;
    }
    return true;
}
static DWORD WINAPI mem_va_stream_thread_fn(void*) {
    bool failed = false;
    u64 last_checkpoint_ms = 0;
    for (;;) {
        bool error = false;
        bool progressed = mem_va_stream_drain_batch(false, &error, 0);
        if (error) {
            InterlockedExchange(&g_va_stream_error, 1);
            failed = true; // no final drain: rows of the failed batch may already be in the
            break;         // file uncommitted and must not be emitted a second time
        }
        u64 budget_end = (u64)InterlockedAdd64(&g_va_stream_budget_end, 0);
        if (budget_end != 0 && g_va_stream_watermark >= budget_end)
            break; // session seq budget reached: finalize with explicit truncation
        if (WaitForSingleObject(g_va_stream_stop_event, 0) == WAIT_OBJECT_0)
            break; // poll stop even while continuously progressed, not only when idle
        if (progressed)
            continue;
        if (GetTickCount64() - last_checkpoint_ms >= MEM_VA_STREAM_CHECKPOINT_MS) {
            bool cp_error = false;
            if (mem_va_stream_checkpoint(&cp_error)) {
                last_checkpoint_ms = GetTickCount64();
            } else if (cp_error) {
                InterlockedExchange(&g_va_stream_error, 1);
                failed = true;
                break;
            }
        }
        if (WaitForSingleObject(g_va_stream_stop_event, MEM_VA_STREAM_POLL_MS) == WAIT_OBJECT_0)
            break;
    }
    // Final pass on clean stop only: drain to a target captured once here, so stop terminates
    // even while producers keep appending; holes confirmed immediately.
    u64 final_target = (u64)InterlockedAdd64(&g_va_next_seq, 0);
    for (;;) {
        if (failed)
            break;
        bool error = false;
        bool progressed = mem_va_stream_drain_batch(true, &error, final_target);
        if (error) {
            InterlockedExchange(&g_va_stream_error, 1);
            break;
        }
        if (!progressed)
            break;
    }
    if (InterlockedAdd(&g_va_stream_error, 0) == 0) {
        char line[512];
        u64 bound_time = mem_va_history_time_now(); // before the seq read, as checkpoints
        u64 newest = (u64)InterlockedAdd64(&g_va_next_seq, 0);
        u64 budget_end = (u64)InterlockedAdd64(&g_va_stream_budget_end, 0);
        if (g_va_stream_watermark != newest)
            bound_time = 0; // not caught up (incl. seqs excluded past the budget cap, which
                            // would otherwise extend the bound to trailer time): no bound
        int truncated = budget_end != 0 && g_va_stream_watermark >= budget_end ? 1 : 0;
        int len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                              "# va-history-end stream_complete=1 rows_emitted=%llu holes=%llu "
                              "dropped_overflow=%llu events_appended=%llu newest_seq_at_end=%llu "
                              "snapshot_time_filetime100ns=%llu stream_truncated=%d "
                              "stream_budget_end=%llu\n",
                              g_va_stream_rows_total, g_va_stream_holes_total,
                              (u64)InterlockedAdd64(&g_va_dropped_overflow, 0), newest, newest,
                              bound_time, truncated, budget_end);
        bool trailer_ok = len != -1 && mem_va_stream_write(line) && fflush(g_va_stream_file) == 0;
        if (!trailer_ok)
            InterlockedExchange(&g_va_stream_error, 1); // final I/O failure is reported, not hidden
    }
    if (g_va_stream_file != nullptr) {
        if (fclose(g_va_stream_file) != 0)
            InterlockedExchange(&g_va_stream_error, 1);
        g_va_stream_file = nullptr;
    }
    InterlockedExchange(&g_va_stream_enabled, 0); // unguard producers however the thread ends
    return 0;
}

bool mem_va_history_stream_start(const char* path) {
    if (path == nullptr || path[0] == 0 || strlen(path) >= sizeof(g_va_stream_path))
        return false;
    AcquireSRWLockExclusive(&g_va_stream_lock);
    bool ok = false;
    if (g_va_stream_thread != nullptr) {
        ok = strcmp(path, g_va_stream_path) == 0; // already running: only for this same path
    } else {
        FILE* f = nullptr;
        HANDLE stop_event = nullptr;
        do {
            if (fopen_s(&f, path, "a+b") != 0 || f == nullptr)
                break;
            if (_fseeki64(f, 0, SEEK_END) != 0)
                break;
            s64 size = _ftelli64(f);
            if (size == -1)
                break;
            bool fresh = size == 0;
            u64 resume_offset = 0, last_complete = 0;
            bool anchors_ok = true;
            if (!fresh) {
                if (!mem_va_stream_scan(f, &anchors_ok, &resume_offset, &last_complete) || !anchors_ok)
                    break; // another run's file: left byte-for-byte untouched
                if (_chsize_s(_fileno(f), (long long)resume_offset) != 0)
                    break; // drop the uncommitted tail (interrupted batch), keep complete chunks
                if (_fseeki64(f, (s64)resume_offset, SEEK_SET) != 0)
                    break;
            }
            u64 watermark = 0, pre_overwritten = 0;
            if (!fresh && last_complete != 0) {
                watermark = last_complete;
            } else {
                u64 first = mem_va_first_seq();
                watermark = first != 0 ? first - 1 : 0;
                pre_overwritten = watermark;
            }
            if (fresh) {
                char line[512];
                int len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                                      "# va-history format=1 stream=1 capacity=%llu "
                                      "ring_overwritten=%llu\n",
                                      (u64)MEM_VA_HISTORY_CAPACITY, pre_overwritten);
                if (len == -1)
                    break;
                g_va_stream_file = f;
                if (!mem_va_stream_write(line))
                    break;
                len = _snprintf_s(line, sizeof(line), _TRUNCATE,
                                  "# time_unit=filetime100ns qpc_freq=%llu boot_qpc=%llu "
                                  "boot_filetime100ns=%llu stream_started_filetime100ns=%llu\n",
                                  g_va_clock_freq, g_va_anchor_qpc, g_va_anchor_filetime100ns,
                                  mem_va_history_time_now());
                if (len == -1 || !mem_va_stream_write(line))
                    break;
                if (!mem_va_stream_write(
                        "seq,time_filetime100ns,generation,base,size,category,action,flags\n"))
                    break;
                if (fflush(f) != 0)
                    break;
            }
            strcpy_s(g_va_stream_path, path);
            g_va_stream_file = f;
            g_va_stream_watermark = watermark;
            g_va_stream_rows_total = 0;
            g_va_stream_holes_total = 0;
            g_va_stream_hole_candidate = 0;
            InterlockedExchange64(&g_va_streamed_seq, (LONG64)watermark);
            InterlockedExchange64(&g_va_stream_budget_end,
                                  (LONG64)(watermark + MEM_VA_STREAM_MAX_SEQ_BUDGET));
            InterlockedExchange(&g_va_stream_error, 0);
            stop_event = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (stop_event == nullptr)
                break;
            g_va_stream_stop_event = stop_event;
            InterlockedExchange(&g_va_stream_enabled, 1);
            g_va_stream_thread = CreateThread(nullptr, 0, mem_va_stream_thread_fn, nullptr, 0, nullptr);
            if (g_va_stream_thread == nullptr) {
                InterlockedExchange(&g_va_stream_enabled, 0);
                g_va_stream_stop_event = nullptr;
                break;
            }
            if (!g_va_stream_atexit_registered) {
                atexit(mem_va_history_stream_stop);
                g_va_stream_atexit_registered = true;
            }
            ok = true;
        } while (false);
        if (!ok) {
            InterlockedExchange(&g_va_stream_enabled, 0);
            if (g_va_stream_file == f)
                g_va_stream_file = nullptr;
            if (stop_event != nullptr) {
                if (g_va_stream_stop_event == stop_event)
                    g_va_stream_stop_event = nullptr;
                CloseHandle(stop_event);
            }
            if (f != nullptr)
                fclose(f);
        }
    }
    ReleaseSRWLockExclusive(&g_va_stream_lock);
    return ok;
}

void mem_va_history_stream_stop() {
    AcquireSRWLockExclusive(&g_va_stream_lock);
    if (g_va_stream_thread != nullptr) {
        SetEvent(g_va_stream_stop_event);
        WaitForSingleObject(g_va_stream_thread, INFINITE);
        CloseHandle(g_va_stream_thread);
        g_va_stream_thread = nullptr;
        CloseHandle(g_va_stream_stop_event);
        g_va_stream_stop_event = nullptr;
    }
    ReleaseSRWLockExclusive(&g_va_stream_lock);
}

static bool mem_va_stream_env_path(char* out, usize out_size) {
    DWORD n = GetEnvironmentVariableA("SLUDGE_VA_HISTORY_DUMP", out, (DWORD)out_size);
    return n != 0 && out_size > (u64)n;
}

u32 mem_audit_classify(const void* addr) {
    const u8* p = (const u8*)addr;
    u64 span = g_mem.total_pages * MEM_PAGE_SIZE;
    if (g_mem.linear && p >= g_mem.linear && span > (u64)(p - g_mem.linear))
        return MEM_AUDIT_CHUNK;
    if (!TryAcquireSRWLockShared(&g_audit_range_lock)) {
        InterlockedIncrement64(&g_audit_contended);
        return MEM_AUDIT_OTHER;
    }
    u64 at = (u64)p;
    u32 kind = MEM_AUDIT_OTHER;
    for (u32 i = 0; i < g_audit_range_high; i++)
        if (g_audit_ranges[i].base && at >= g_audit_ranges[i].base && g_audit_ranges[i].end > at) {
            kind = g_audit_ranges[i].kind;
            break;
        }
    ReleaseSRWLockShared(&g_audit_range_lock);
    return kind;
}

static volatile long g_audit_reg_fail_logged;

bool mem_audit_register_range(const void* base, u64 size, u32 kind) {
    if (!base || !size || size > ~0ull - (u64)base ||
        (kind != MEM_AUDIT_D3D_HEAP && kind != MEM_AUDIT_STAGING_RING)) {
        if (!InterlockedCompareExchange(&g_audit_reg_fail_logged, 1, 0))
            LOG_E("memory", "audit range registration rejected (invalid range or kind %u)", kind);
        return false;
    }
    AcquireSRWLockExclusive(&g_audit_range_lock);
    for (u32 i = 0; i != MEM_AUDIT_REGISTRY_SLOTS; i++) {
        if (!g_audit_ranges[i].base) {
            g_audit_ranges[i].base = (u64)base;
            g_audit_ranges[i].end = (u64)base + size;
            g_audit_ranges[i].kind = kind;
            g_audit_ranges[i].va_generation = mem_va_next_generation();
            if (i + 1 > g_audit_range_high)
                g_audit_range_high = i + 1;
            mem_va_append(g_audit_ranges[i].va_generation, (u64)base, size,
                          kind == MEM_AUDIT_D3D_HEAP ? MEM_VA_CAT_D3D_HEAP : MEM_VA_CAT_STAGING_RING,
                          MEM_VA_RESERVE, 0);
            ReleaseSRWLockExclusive(&g_audit_range_lock);
            return true;
        }
    }
    ReleaseSRWLockExclusive(&g_audit_range_lock);
    if (!InterlockedCompareExchange(&g_audit_reg_fail_logged, 1, 0))
        LOG_E("memory", "audit range registration table full (%u slots)", MEM_AUDIT_REGISTRY_SLOTS);
    return false;
}

bool mem_audit_unregister_range(const void* base) {
    AcquireSRWLockExclusive(&g_audit_range_lock);
    bool done = false;
    for (u32 i = 0; i < g_audit_range_high && !done; i++)
        if (g_audit_ranges[i].base == (u64)base) {
            u64 generation = g_audit_ranges[i].va_generation;
            u64 end = g_audit_ranges[i].end;
            u32 kind = g_audit_ranges[i].kind;
            g_audit_ranges[i] = {};
            while (g_audit_range_high > 0 && !g_audit_ranges[g_audit_range_high - 1].base)
                g_audit_range_high--;
            mem_va_append(generation, (u64)base, end - (u64)base,
                          kind == MEM_AUDIT_D3D_HEAP ? MEM_VA_CAT_D3D_HEAP : MEM_VA_CAT_STAGING_RING,
                          MEM_VA_RELEASE, 0);
            done = true;
        }
    ReleaseSRWLockExclusive(&g_audit_range_lock);
    return done;
}

// One category rule for every fault path: a fault settled in a placeholder or lazy range is CHUNK
// (title physical memory), whatever claimed it; SECTION ranges are never CHUNK. Tracking returns
// the range flags from its existing lookup, so early exits skip mem_audit_classify entirely on chunks.
static inline bool mem_audit_flags_are_chunk(u32 range_flags) {
    return (range_flags & (MEM_RANGE_PLACEHOLDER | MEM_RANGE_LAZY)) && !(range_flags & MEM_RANGE_SECTION);
}

static void mem_audit_note(u32 cat, u32 outcome, bool handled) {
    u32 shard = ((GetCurrentThreadId() * 0x9E3779B1u) >> 28) & (MEM_AUDIT_SHARDS - 1);
    MemAuditShard& s = g_audit_shards[shard];
    InterlockedIncrement64(&s.cat[cat]);
    InterlockedIncrement64(&s.outcome[outcome]);
    if (handled) {
        InterlockedIncrement64(&s.cat_handled[cat]);
        InterlockedIncrement64(&s.outcome_handled[outcome]);
    }
}

bool mem_audit_snapshot(MemAuditSnapshot* out, bool drain) {
    if (!out)
        return false;
    *out = {};
    for (u32 sh = 0; sh < MEM_AUDIT_SHARDS; sh++) {
        MemAuditShard& s = g_audit_shards[sh];
        for (u32 i = 0; i != MEM_AUDIT_CATEGORY_COUNT; i++) {
            out->cat[i] +=
                (u64)(drain ? InterlockedExchange64(&s.cat[i], 0) : InterlockedAdd64(&s.cat[i], 0));
            out->cat_handled[i] += (u64)(drain ? InterlockedExchange64(&s.cat_handled[i], 0)
                                               : InterlockedAdd64(&s.cat_handled[i], 0));
        }
        for (u32 i = 0; i != MEM_AUDIT_OUTCOME_COUNT; i++) {
            out->outcome[i] +=
                (u64)(drain ? InterlockedExchange64(&s.outcome[i], 0) : InterlockedAdd64(&s.outcome[i], 0));
            out->outcome_handled[i] += (u64)(drain ? InterlockedExchange64(&s.outcome_handled[i], 0)
                                                   : InterlockedAdd64(&s.outcome_handled[i], 0));
        }
    }
    out->contended = (u64)(drain ? InterlockedExchange64(&g_audit_contended, 0)
                                 : InterlockedAdd64(&g_audit_contended, 0));
    return true;
}

// Cadence rides console_memory_check (texture_sync_submit): if submission itself stalls, reports stall
// with it (counters keep accumulating; chunk-create LOG_I lines still emit immediately). Counter
// drains use InterlockedExchange, so a fault racing the drain lands in the next period, never lost
// unsafely. The reporting guard is released on every path out of the gather below. Registry
// unregister (ring retire) takes the exclusive lock and can wait for in-flight VEH scans (bounded,
// short); the VEH only ever try-locks, so it can never block on unregister -- no deadlock cycle.
void mem_audit_report_if_due(bool force) {
    u64 now = GetTickCount64();
    if (!force && 10000 > now - g_audit_last_report_ms)
        return;
    if (InterlockedCompareExchange(&g_audit_reporting, 1, 0))
        return;
    u64 gap_ms = g_audit_last_report_ms ? now - g_audit_last_report_ms : 0;
    g_audit_last_report_ms = now;
    u32 created = 0;
    u64 bound = 0, ph_reserved = 0, ph_backed = 0, committed = 0, section_reserved = 0;
    // Snapshot per-chunk audit state (single reporter, so plain statics are safe here).
    static u64 snap_created[MAX_CHUNKS], snap_now[MAX_CHUNKS], snap_peak[MAX_CHUNKS], snap_binds[MAX_CHUNKS];
    AcquireSRWLockShared(&g_mem.phys_lock);
    created = g_mem.chunks_created;
    bound = g_mem.bound_real;
    for (u32 i = 0; i != g_mem.chunk_count; i++) {
        snap_created[i] = g_mem.chunk_created_ms[i];
        snap_now[i] = g_mem.chunk_bound_now[i];
        snap_peak[i] = g_mem.chunk_bound_peak[i];
        snap_binds[i] = g_mem.chunk_binds[i];
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    AcquireSRWLockShared(&g_mem.range_lock);
    for (u32 i = 0; i != g_mem.range_count; i++) {
        RangeSlot& s = g_mem.ranges[i];
        if (s.info.flags & MEM_RANGE_PLACEHOLDER) {
            ph_reserved += s.info.size;
            for (u32 r = 0; r != s.region_count; r++)
                if (s.regions[r].pfn != REGION_PLACEHOLDER)
                    ph_backed += (u64)(region_end(&s, r) - s.regions[r].first_page) * MEM_PAGE_SIZE;
        } else if (s.info.flags & MEM_RANGE_SECTION) {
            section_reserved += s.info.size;
        } else if (s.all_committed) {
            committed += s.info.size;
        } else if (s.committed) {
            u64 words = (range_host_pages(&s) + 63) / 64;
            for (u64 w = 0; w != words; w++)
                committed += (u64)__popcnt64(s.committed[w]) * HOST_PAGE;
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    u64 heap_reg = 0, ring_reg = 0;
    AcquireSRWLockShared(&g_audit_range_lock);
    for (u32 i = 0; i != MEM_AUDIT_REGISTRY_SLOTS; i++) {
        if (!g_audit_ranges[i].base)
            continue;
        u64 bytes = g_audit_ranges[i].end - g_audit_ranges[i].base;
        if (g_audit_ranges[i].kind == MEM_AUDIT_D3D_HEAP)
            heap_reg += bytes;
        else
            ring_reg += bytes;
    }
    ReleaseSRWLockShared(&g_audit_range_lock);
    MemAuditSnapshot snap = {};
    mem_audit_snapshot(&snap, true);
    LOG_I("memory",
          "audit(+%llums since last, submit-driven cadence): chunks created=%u (+%u) committed=%lluMiB "
          "bound=%lluMiB (+%lldMiB); guest placeholder "
          "reserved(not committed)=%lluMiB backed=%lluMiB, lazy/plain committed=%lluMiB, section "
          "reserved(not committed here)=%lluMiB; registered CPU-mapped D3D-heap=%lluMiB ring/staging=%lluMiB "
          "(D3D default heaps have no CPU mapping and cannot fault on CPU); decommit(total)=%lluMiB/%lld "
          "release(successful range-release, reserved bytes)=%lluMiB/%lld",
          gap_ms, created, created - g_audit_last_chunks, (u64)created * MEM_CHUNK_SIZE / MiB(1),
          bound * MEM_PAGE_SIZE / MiB(1), (s64)((s64)bound - (s64)g_audit_last_bound) * MEM_PAGE_SIZE / MiB(1),
          ph_reserved / MiB(1), ph_backed / MiB(1), committed / MiB(1), section_reserved / MiB(1),
          heap_reg / MiB(1), ring_reg / MiB(1),
          (u64)g_audit_decommit_bytes / MiB(1), g_audit_decommit_count,
          (u64)g_audit_release_bytes / MiB(1), g_audit_release_count);
    LOG_I("memory",
          "audit faults(10s) cat[chunk,heap,ring,other] outcome[pending,lazy,allowed,tracked,unclaimed]: "
          "chunk=%llu/%llu heap=%llu/%llu ring=%llu/%llu other=%llu/%llu contended=%llu; "
          "pending=%llu/%llu lazy=%llu/%llu allowed=%llu/%llu tracked=%llu/%llu unclaimed=%llu/%llu",
          snap.cat[0], snap.cat_handled[0], snap.cat[1], snap.cat_handled[1], snap.cat[2],
          snap.cat_handled[2], snap.cat[3], snap.cat_handled[3], snap.contended, snap.outcome[0],
          snap.outcome_handled[0], snap.outcome[1], snap.outcome_handled[1], snap.outcome[2],
          snap.outcome_handled[2], snap.outcome[3], snap.outcome_handled[3], snap.outcome[4],
          snap.outcome_handled[4]);
    // Changed per-chunk rows only (bounded: at most chunk_count lines, only when state moved).
    // Chunks have no release/decommit path by design, so release/decommit per chunk is always zero;
    // frame frees appear as boundNow drops.
    for (u32 i = 0; i != g_mem.chunk_count; i++) {
        if (!snap_created[i])
            continue;
        if (snap_now[i] == g_audit_chunk_last_bound[i] && snap_peak[i] == g_audit_chunk_last_peak[i] &&
            snap_created[i] == g_audit_chunk_seen_created[i])
            continue;
        LOG_I("memory", "audit chunk %u: created@%llu ms boundNow=%lluMiB peak=%lluMiB delta=%+lldMiB binds=%llu",
              i, snap_created[i], snap_now[i] * MEM_PAGE_SIZE / MiB(1), snap_peak[i] * MEM_PAGE_SIZE / MiB(1),
              (s64)((s64)snap_now[i] - (s64)g_audit_chunk_last_bound[i]) * (s64)MEM_PAGE_SIZE / (s64)MiB(1),
              snap_binds[i]);
        g_audit_chunk_last_bound[i] = snap_now[i];
        g_audit_chunk_last_peak[i] = snap_peak[i];
        g_audit_chunk_seen_created[i] = snap_created[i];
    }
    g_audit_last_chunks = created;
    g_audit_last_bound = bound;
    MemVaHistoryInfo va_info;
    mem_va_history_info(&va_info);
    LOG_I("memory",
          "audit va-history: events_appended=%llu oldest_seq=%llu newest_seq=%llu truncated=%d "
          "capacity=%llu streamed_seq=%llu dropped_overflow=%llu streaming=%d (SLUDGE_VA_HISTORY_DUMP streams the CSV history incrementally; see docs/wpr/README.md)",
          va_info.events_appended, va_info.oldest_seq, va_info.newest_seq, va_info.truncated ? 1 : 0,
          va_info.capacity, va_info.streamed_seq, va_info.dropped_overflow, va_info.streaming ? 1 : 0);
    char va_dump_path[MEM_VA_STREAM_PATH_MAX];
    if (mem_va_stream_env_path(va_dump_path, sizeof(va_dump_path)) &&
        !mem_va_history_stream_start(va_dump_path)) {
        static bool va_dump_fail_logged; // single reporter (g_audit_reporting), plain static is safe
        if (!va_dump_fail_logged) {
            va_dump_fail_logged = true;
            LOG_W("memory", "cannot start VA history stream to %s", va_dump_path);
        }
    }
    InterlockedExchange(&g_audit_reporting, 0);
}

u64 mem_audit_chunk_bound_pages(u32 chunk) {
    if (chunk >= g_mem.chunk_count)
        return 0;
    AcquireSRWLockShared(&g_mem.phys_lock);
    u64 now = g_mem.chunk_bound_now[chunk];
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return now;
}

u64 mem_audit_chunk_bound_peak_pages(u32 chunk) {
    if (chunk >= g_mem.chunk_count)
        return 0;
    AcquireSRWLockShared(&g_mem.phys_lock);
    u64 peak = g_mem.chunk_bound_peak[chunk];
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return peak;
}

bool mem_init(u64 physical_bytes) {
    InitializeSRWLock(&g_mem.phys_lock);
    InitializeSRWLock(&g_mem.range_lock);
    mem_va_clock_init(); // anchor before the VEH exists: fault-path appends only read it

    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    g_mem.virtual_alloc2 = (VirtualAlloc2Fn)GetProcAddress(kb, "VirtualAlloc2");
    g_mem.map_view3 = (MapViewOfFile3Fn)GetProcAddress(kb, "MapViewOfFile3");
    g_mem.unmap_view2 = (UnmapViewOfFile2Fn)GetProcAddress(kb, "UnmapViewOfFile2");
    if (!g_mem.virtual_alloc2 || !g_mem.map_view3 || !g_mem.unmap_view2) {
        LOG_E("memory", "placeholder APIs unavailable (Windows 10 1803+ required)");
        return false;
    }

    physical_bytes = ALIGN_UP(physical_bytes, MEM_CHUNK_SIZE);
    g_mem.total_pages = physical_bytes >> MEM_PAGE_SHIFT;
    g_mem.chunk_count = (u32)(physical_bytes / MEM_CHUNK_SIZE);
    if (g_mem.chunk_count > MAX_CHUNKS) {
        LOG_E("memory", "physical memory size %llu MiB exceeds %u chunks", physical_bytes >> 20, MAX_CHUNKS);
        return false;
    }
    // The linear view is one placeholder per chunk; a chunk's section replaces its placeholder when
    // the chunk is created.
    g_mem.linear =
        (u8*)g_mem.virtual_alloc2(GetCurrentProcess(), nullptr, physical_bytes,
                                  MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0);
    if (!g_mem.linear) {
        LOG_E("memory", "cannot reserve the physical memory view (%lu)", GetLastError());
        return false;
    }
    for (u32 i = 0; i + 1 < g_mem.chunk_count; i++) {
        if (!VirtualFree(g_mem.linear + (u64)i * MEM_CHUNK_SIZE, MEM_CHUNK_SIZE,
                         MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) {
            LOG_E("memory", "cannot split the physical memory view (%lu)", GetLastError());
            return false;
        }
    }
    // The whole linear view is one template reservation; each chunk's COMMIT lands inside it.
    g_va_linear_generation = mem_va_next_generation();
    mem_va_append(g_va_linear_generation, (u64)g_mem.linear, physical_bytes, MEM_VA_CAT_CHUNK_LINEAR,
                  MEM_VA_RESERVE, 0);
    u64 words = (g_mem.total_pages + 63) / 64;
    u64 table_bytes = words * 8 * 3 + g_mem.total_pages * 4 * 2 + g_mem.total_pages * 8 +
                      g_mem.total_pages * sizeof(u32) * 2; // frame_alias_head and frame_generation
    u8* tables = (u8*)VirtualAlloc(nullptr, table_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!tables) {
        LOG_E("memory", "cannot allocate page frame tables (%lu)", GetLastError());
        return false;
    }
    g_mem.id_bitmap = (u64*)tables;
    g_mem.real_bitmap = g_mem.id_bitmap + words;
    g_mem.dirty_bitmap = g_mem.real_bitmap + words;
    g_mem.id_to_real = (u32*)(g_mem.dirty_bitmap + words);
    g_mem.real_to_id = g_mem.id_to_real + g_mem.total_pages;
    g_mem.frame_va = (u64*)(g_mem.real_to_id + g_mem.total_pages);
    g_mem.frame_alias_head = (u32*)(g_mem.frame_va + g_mem.total_pages);
    g_mem.frame_generation = (u32*)(g_mem.frame_alias_head + g_mem.total_pages);
    memset(g_mem.id_to_real, 0xFF, g_mem.total_pages * 4);
    memset(g_mem.frame_alias_head, 0xFF, g_mem.total_pages * sizeof(u32));
    g_mem.alias_free = ALIAS_NONE;
    // Frame 0 is never handed out: titles map page number 0 where they want no page (see
    // map_span_locked), so it must not name a frame.
    bit_set(g_mem.id_bitmap, 0);
    g_mem.used_pages = 1;
    g_mem.id_hint = 1;

    g_mem.gpu_lowest = GiB(2);
    g_mem.gpu_highest = (1ull << 40) - 1;

    tracking_init();
    g_retry_address.init();
    g_retry_count.init();

    // First in line: faults on pending pages are ours, not crashes.
    if (!AddVectoredExceptionHandler(1, on_access_fault)) {
        LOG_E("memory", "cannot install the page backing handler");
        return false;
    }

    {
        char va_stream_path[MEM_VA_STREAM_PATH_MAX];
        if (mem_va_stream_env_path(va_stream_path, sizeof(va_stream_path)) &&
            !mem_va_history_stream_start(va_stream_path))
            LOG_W("memory", "cannot start VA history stream to %s", va_stream_path);
    }
    LOG_I("memory", "physical memory: %llu MiB (%llu pages), linear view at %p", physical_bytes >> 20,
          g_mem.total_pages, g_mem.linear);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Physical pages

u64 mem_physical_total_pages() {
    return g_mem.total_pages;
}
u64 mem_physical_used_pages() {
    return g_mem.used_pages;
}

u32 mem_physical_chunk_count() {
    return g_mem.chunk_count;
}

u64 mem_physical_bound_pages() {
    u64 bound = 0;
    AcquireSRWLockShared(&g_mem.phys_lock);
    for (u64 w = 0; w < (g_mem.total_pages + 63) / 64; w++)
        bound += __popcnt64(g_mem.real_bitmap[w]);
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return bound;
}

u64 mem_physical_bound_pages_at(const void* va, u64 size) {
    u64 bound = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(va);
    if (s && (s->info.flags & MEM_RANGE_PLACEHOLDER)) {
        u64 first = (u64)((const u8*)va - s->info.base) >> MEM_PAGE_SHIFT;
        u64 last = ((u64)((const u8*)va - s->info.base) + size + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
        last = last < range_pages(s) ? last : range_pages(s);
        AcquireSRWLockShared(&g_mem.phys_lock);
        for (u64 i = first; i < last; i++) {
            u32 id = frame_at_locked(s, (u32)i);
            bound += id != MEM_INVALID_PFN && g_mem.id_to_real[id] != MEM_INVALID_PFN;
        }
        ReleaseSRWLockShared(&g_mem.phys_lock);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return bound;
}

u32 mem_physical_chunks_created() {
    u32 created = 0;
    for (u32 i = 0; i < g_mem.chunk_count; i++)
        created += g_mem.chunks[i] != nullptr;
    return created;
}
void* mem_physical_chunk(u32 index) {
    return index < g_mem.chunk_count ? g_mem.chunks[index] : nullptr;
}

bool mem_linear_location(const void* host, u32* chunk, u64* offset) {
    u64 at = (u64)((const u8*)host - g_mem.linear);
    if ((const u8*)host < g_mem.linear || at >= g_mem.total_pages << MEM_PAGE_SHIFT)
        return false;
    *chunk = (u32)(at / MEM_CHUNK_SIZE);
    *offset = at % MEM_CHUNK_SIZE;
    return true;
}

static u8* real_ptr(u32 real) {
    return g_mem.linear + ((u64)real << MEM_PAGE_SHIFT);
}

bool mem_commit_available(u64 bytes) {
    MEMORYSTATUSEX m = {sizeof(m)};
    return !GlobalMemoryStatusEx(&m) || m.ullAvailPageFile >= bytes;
}

static MemChunkListener g_chunk_listener;

void mem_set_chunk_listener(MemChunkListener listener) {
    g_chunk_listener = listener;
}

// Creates the section for a chunk and maps it into its slot of the linear view. phys_lock held.
static void create_chunk(u32 index) {
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_COMMIT,
                                        (DWORD)(MEM_CHUNK_SIZE >> 32), (DWORD)MEM_CHUNK_SIZE, nullptr);
    if (!section)
        FATAL("cannot commit %llu MiB of physical memory (%lu): the system is out of commit", MEM_CHUNK_SIZE >> 20,
              GetLastError());
    u8* slot = g_mem.linear + (u64)index * MEM_CHUNK_SIZE;
    if (!g_mem.map_view3(section, GetCurrentProcess(), slot, 0, MEM_CHUNK_SIZE, MEM_REPLACE_PLACEHOLDER,
                         PAGE_READWRITE, nullptr, 0))
        FATAL("cannot map physical memory chunk %u (%lu)", index, GetLastError());
    g_mem.chunks[index] = section;
    g_mem.chunks_created++;
    g_mem.chunk_created_ms[index] = GetTickCount64();
    mem_va_append(g_va_linear_generation, (u64)(g_mem.linear + (u64)index * MEM_CHUNK_SIZE),
                  MEM_CHUNK_SIZE, MEM_VA_CAT_CHUNK_LINEAR, MEM_VA_COMMIT, 0);
    LOG_I("memory", "physical chunk %u committed (%llu MiB) at %llu ms, bound %llu MiB", index,
          MEM_CHUNK_SIZE >> 20, g_mem.chunk_created_ms[index], g_mem.bound_real * MEM_PAGE_SIZE >> 20);
    if (g_chunk_listener)
        g_chunk_listener(index, slot);
}

// Whether the chunks made so far have frames free beyond a slack of an eighth: worth filling before
// another chunk takes commit charge (every chunk is committed whole). phys_lock held.
static bool chunks_have_room() {
    u64 capacity = (u64)g_mem.chunks_created * MEM_CHUNK_PAGES;
    return capacity - g_mem.bound_real > capacity / 8;
}

// Claims a region that has no real frame bound and no range slice preferring it, for a slice: first
// in chunks that exist already, which keeps commit charge close to what is used. Returns its first
// real frame, or MEM_INVALID_PFN. phys_lock held.
static u32 claim_free_region() {
    const u32 regions = (u32)(g_mem.total_pages / REGION_PAGES);
    const u32 per_chunk = (u32)(MEM_CHUNK_PAGES / REGION_PAGES);
    for (int pass = 0; pass < 2; pass++) {
        for (u32 r = 0; r < regions; r++) {
            bool created = g_mem.chunks[r / per_chunk] != nullptr;
            if (g_mem.region_claimed[r] || created != (pass == 0))
                continue;
            const u64* w = g_mem.real_bitmap + (u64)r * (REGION_PAGES / 64);
            u64 any = 0;
            for (u32 i = 0; i < REGION_PAGES / 64; i++)
                any |= w[i];
            if (!any) {
                g_mem.region_claimed[r] = true;
                return r * REGION_PAGES;
            }
        }
    }
    return MEM_INVALID_PFN;
}

// A free real frame: in chunks that exist, outside regions slices claimed if possible, then in the
// holes of claimed regions; only then in a new chunk. phys_lock held.
static u32 find_free_real() {
    const u64 words = g_mem.total_pages / 64;
    const u64 start = g_mem.real_hint / 64;
    for (int pass = 0; pass < 4; pass++) {
        bool existing_only = pass < 2, unclaimed_only = pass % 2 == 0;
        for (u64 n = 0; n < words; n++) {
            u64 w = (start + n) % words;
            u64 first = w * 64;
            if (existing_only && !g_mem.chunks[first / MEM_CHUNK_PAGES])
                continue;
            if (unclaimed_only && g_mem.region_claimed[first / REGION_PAGES])
                continue;
            u64 free = ~g_mem.real_bitmap[w];
            if (!free)
                continue;
            unsigned long bit;
            _BitScanForward64(&bit, free);
            u64 i = first + bit;
            g_mem.real_hint = i + 1 < g_mem.total_pages ? i + 1 : 0;
            return (u32)i;
        }
    }
    FATAL("no free real page frame although allocated IDs reserve them");
}

static volatile LONG64 g_bind_generation = 1;

u64 mem_physical_bind_generation() {
    return (u64)g_bind_generation;
}

// Binds frame ID `id` to real memory, at `preferred` if that frame is free. Chunks are created as
// needed and recycled frames are zeroed, so a frame reads as zero until written. phys_lock held.
static u32 bind_frame(u32 id, u32 preferred) {
    u32 real = g_mem.id_to_real[id];
    if (real != MEM_INVALID_PFN)
        return real;
    // The preferred frame only where it costs no new chunk while the others have room.
    bool usable = preferred < g_mem.total_pages && !bit_get(g_mem.real_bitmap, preferred) &&
                  (g_mem.chunks[preferred / MEM_CHUNK_PAGES] || !chunks_have_room());
    real = usable ? preferred : find_free_real();
    bit_set(g_mem.real_bitmap, real);
    g_mem.bound_real++;
    InterlockedIncrement64(&g_bind_generation); // readers of zeros promote what is bound now
    g_mem.id_to_real[id] = real;
    g_mem.real_to_id[real] = id;
    u32 chunk = real / (u32)MEM_CHUNK_PAGES;
    if (!g_mem.chunks[chunk])
        create_chunk(chunk);
    g_mem.chunk_bound_now[chunk]++;
    g_mem.chunk_binds[chunk]++;
    if (g_mem.chunk_bound_now[chunk] > g_mem.chunk_bound_peak[chunk])
        g_mem.chunk_bound_peak[chunk] = g_mem.chunk_bound_now[chunk];
    if (bit_get(g_mem.dirty_bitmap, real)) {
        memset(real_ptr(real), 0, MEM_PAGE_SIZE);
        bit_clear(g_mem.dirty_bitmap, real);
    }
    return real;
}

// The frame ID behind page number `pfn`, or MEM_INVALID_PFN unless that's an allocated frame.
// phys_lock held (shared is enough).
static u32 frame_of_locked(u64 pfn) {
    u64 id = pfn >> MEM_PAGE_NUMBER_SHIFT;
    // Frame 0 is reserved (see mem_init): page number 0 names no frame.
    if ((pfn & ((1u << MEM_PAGE_NUMBER_SHIFT) - 1)) || id == 0 || id >= g_mem.total_pages ||
        !bit_get(g_mem.id_bitmap, id))
        return MEM_INVALID_PFN;
    return (u32)id;
}

u32 mem_physical_generation(u64 pfn) {
    AcquireSRWLockShared(&g_mem.phys_lock);
    u32 id = frame_of_locked(pfn);
    u32 generation = id != MEM_INVALID_PFN ? g_mem.frame_generation[id] : 0;
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return generation;
}

bool mem_physical_bound(u64 pfn) {
    AcquireSRWLockShared(&g_mem.phys_lock);
    u32 id = frame_of_locked(pfn);
    bool bound = id != MEM_INVALID_PFN && g_mem.id_to_real[id] != MEM_INVALID_PFN;
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return bound;
}

u8* mem_physical_bound_ptr(u64 pfn) {
    AcquireSRWLockShared(&g_mem.phys_lock);
    u32 id = frame_of_locked(pfn);
    u32 real = id != MEM_INVALID_PFN ? g_mem.id_to_real[id] : MEM_INVALID_PFN;
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return real != MEM_INVALID_PFN ? real_ptr(real) : nullptr;
}

static MemFramesFreedListener g_frames_freed_listener;

void mem_set_frames_freed_listener(MemFramesFreedListener listener) {
    g_frames_freed_listener = listener;
}

u8* mem_physical_ptr(u64 pfn) {
    AcquireSRWLockExclusive(&g_mem.phys_lock);
    u32 id = frame_of_locked(pfn);
    u32 real = id != MEM_INVALID_PFN ? bind_frame(id, MEM_INVALID_PFN) : MEM_INVALID_PFN;
    ReleaseSRWLockExclusive(&g_mem.phys_lock);
    return real != MEM_INVALID_PFN ? real_ptr(real) : nullptr;
}

bool mem_physical_alloc(u64 count, u64* pfns) {
    AcquireSRWLockExclusive(&g_mem.phys_lock);
    if (g_mem.used_pages + count > g_mem.total_pages) {
        ReleaseSRWLockExclusive(&g_mem.phys_lock);
        LOG_W("memory", "out of physical memory: want %llu pages, %llu free", count,
              g_mem.total_pages - g_mem.used_pages);
        return false;
    }
    u64 found = 0;
    const u64 total = g_mem.total_pages;
    const u64 nwords = (total + 63ull) >> 6;
    u64 w = g_mem.id_hint >> 6;
    if (w >= nwords)
        w = 0;
    u64 first_bit = g_mem.id_hint & 63ull;
    u64 words_left = nwords + (first_bit ? 1ull : 0ull);
    while (found < count && words_left--) {
        u64 valid_mask = (w + 1 == nwords && (total & 63ull)) ? ((1ull << (total & 63ull)) - 1ull) : ~0ull;
        u64 free_bits = (~g_mem.id_bitmap[w]) & valid_mask;
        if (first_bit) {
            free_bits &= (~0ull << first_bit);
            first_bit = 0;
        }
        while (free_bits && found < count) {
            unsigned long bit = 0;
            _BitScanForward64(&bit, free_bits);
            free_bits &= free_bits - 1ull;
            u64 i = (w << 6) | (u64)bit;
            bit_set(g_mem.id_bitmap, i);
            // A new lifetime, also when the ID is handed out again after being freed: any shadow naming
            // the old (id, generation) can never validate against this allocation. Per ID, so another
            // frame's value means nothing here; wrapping would hand this ID's earlier lifetime out again.
            if (g_mem.frame_generation[i] == 0xFFFFFFFFu)
                FATAL("frame %llu exhausted its lifetime generations", i);
            g_mem.frame_generation[i]++;
            pfns[found++] = i << MEM_PAGE_NUMBER_SHIFT;
            if (found == count) {
                g_mem.id_hint = i + 1 < total ? i + 1 : 0;
                break;
            }
        }
        if (++w >= nwords)
            w = 0;
    }
    SLUDGE_ASSERT(found == count);
    g_mem.used_pages += count;
    ReleaseSRWLockExclusive(&g_mem.phys_lock);
    return true;
}

// Frees frames without telling the listener (the caller does, with no locks held).
static void physical_free(u64 count, const u64* pfns) {
    u32 run_start = MEM_INVALID_PFN;
    u32 run_len = 0;
    AcquireSRWLockExclusive(&g_mem.phys_lock);
    for (u64 k = 0; k < count; k++) {
        u32 id = frame_of_locked(pfns[k]);
        if (id == MEM_INVALID_PFN || id == 0) {
            LOG_W("memory", "freeing invalid/unallocated page frame 0x%llx", pfns[k]);
            continue;
        }
        if (g_mem.frame_va[id])
            LOG_W_ONCE("memory", "frame 0x%x freed while still mapped at 0x%llx; that address goes on showing "
                       "memory given to others", id, g_mem.frame_va[id]);
        bit_clear(g_mem.id_bitmap, id);
        // The generation keeps its last value: frame_of_locked hides it while the ID is unallocated, and
        // the next allocation of this ID increments it, so this ID never repeats a lifetime.
        g_mem.used_pages--;
        tracking_frame_freed(id);
        u32 real = g_mem.id_to_real[id];
        if (real != MEM_INVALID_PFN) {
            g_mem.id_to_real[id] = MEM_INVALID_PFN;
            bit_clear(g_mem.real_bitmap, real);
            g_mem.bound_real--;
            g_mem.chunk_bound_now[real / (u32)MEM_CHUNK_PAGES]--;
            bit_set(g_mem.dirty_bitmap, real);
            // Coalesce contiguous real-frame runs within the same section chunk (each chunk is a separate
            // MapViewOfFile3 VAD, so crossing a chunk boundary makes Windows reject DiscardVirtualMemory).
            if (run_len && real == run_start + run_len && (real % (u32)MEM_CHUNK_PAGES) != 0) {
                run_len++;
            } else {
                if (run_len)
                    DiscardVirtualMemory(real_ptr(run_start), (SIZE_T)run_len * MEM_PAGE_SIZE);
                run_start = real;
                run_len = 1;
            }
        }
    }
    if (run_len)
        DiscardVirtualMemory(real_ptr(run_start), (SIZE_T)run_len * MEM_PAGE_SIZE);
    ReleaseSRWLockExclusive(&g_mem.phys_lock);
}

void mem_physical_free(u64 count, const u64* pfns) {
    physical_free(count, pfns);
    if (g_frames_freed_listener)
        g_frames_freed_listener(count, pfns);
}

// ---------------------------------------------------------------------------------------------
// Ranges
//
// A placeholder range keeps a sorted list of regions that mirrors the address space exactly:
// every region is either one Win32 placeholder or one mapped view of consecutive page frames.
// All changes go through split_at / make_placeholder, which update Windows and the list together,
// so the two never disagree. A Win32 failure in there means they would, which is not recoverable.

static void region_insert(RangeSlot* s, u32 at, MemRegion region) {
    if (s->region_count == s->region_capacity) {
        u32 capacity = s->region_capacity ? s->region_capacity * 2 : 16;
        MemRegion* grown = (MemRegion*)realloc(s->regions, capacity * sizeof(MemRegion));
        if (!grown)
            FATAL("out of memory tracking mappings");
        s->regions = grown;
        s->region_capacity = capacity;
    }
    memmove(&s->regions[at + 1], &s->regions[at], (s->region_count - at) * sizeof(MemRegion));
    s->regions[at] = region;
    s->region_count++;
}

// Replaces regions [first, last] with one region.
static void region_replace(RangeSlot* s, u32 first, u32 last, MemRegion region) {
    s->regions[first] = region;
    u32 removed = last - first;
    if (removed) {
        memmove(&s->regions[first + 1], &s->regions[last + 1],
                (s->region_count - last - 1) * sizeof(MemRegion));
        s->region_count -= removed;
    }
}

static void win_split(u8* va, u64 bytes) {
    if (!VirtualFree(va, bytes, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER))
        FATAL("splitting placeholder at %p+0x%llx failed (%lu)", va, bytes, GetLastError());
}

static void win_coalesce(u8* va, u64 bytes) {
    if (!VirtualFree(va, bytes, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS))
        FATAL("coalescing placeholders at %p (0x%llx bytes) failed (%lu)", va, bytes, GetLastError());
}

static void win_unmap_to_placeholder(u8* va) {
    if (!g_mem.unmap_view2(GetCurrentProcess(), va, MEM_PRESERVE_PLACEHOLDER))
        FATAL("unmapping view at %p failed (%lu)", va, GetLastError());
}

// Maps `pages` consecutive frames starting at `pfn` (all in one chunk) over a placeholder that
// spans exactly [va, va + pages * MEM_PAGE_SIZE).
static void win_map(const RangeSlot* s, u8* va, u32 pfn, u32 pages, u32 protect) {
    HANDLE chunk = g_mem.chunks[pfn / MEM_CHUNK_PAGES];
    u64 offset = (u64)(pfn % MEM_CHUNK_PAGES) << MEM_PAGE_SHIFT;
    void* v = g_mem.map_view3(chunk, GetCurrentProcess(), va, offset, (u64)pages << MEM_PAGE_SHIFT,
                              MEM_REPLACE_PLACEHOLDER, protect, nullptr, 0);
    if (v != va)
        FATAL("mapping frames 0x%x+%u at %p failed (%lu)", pfn, pages, va, GetLastError());
    tracking_view_mapped(s, (u32)((u64)(va - s->info.base) >> MEM_PAGE_SHIFT), pages, pfn);
}

// Ensures a region boundary at `page`. A view that straddles it is unmapped, split and mapped
// again as two views.
static void split_at(RangeSlot* s, u32 page) {
    if (page == 0 || page >= range_pages(s))
        return;
    u32 i = region_find(s, page);
    MemRegion r = s->regions[i];
    if (r.first_page == page)
        return;
    u32 end = region_end(s, i);
    u32 head = page - r.first_page;
    bool view = r.pfn != REGION_PLACEHOLDER;
    if (view)
        win_unmap_to_placeholder(page_va(s, r.first_page));
    win_split(page_va(s, r.first_page), (u64)head << MEM_PAGE_SHIFT);
    if (view) {
        u32 protect = mapping_protect(s);
        win_map(s, page_va(s, r.first_page), r.pfn, head, protect);
        win_map(s, page_va(s, page), r.pfn + head, end - page, protect);
    }
    MemRegion tail = {page, view ? r.pfn + head : REGION_PLACEHOLDER};
    region_insert(s, i + 1, tail);
}

// Turns [first, end) into exactly one placeholder and returns its region index.
static u32 make_placeholder(RangeSlot* s, u32 first, u32 end) {
    split_at(s, first);
    split_at(s, end);
    u32 i0 = region_find(s, first);
    u32 i1 = region_find(s, end - 1);
    for (u32 i = i0; i <= i1; i++) {
        if (s->regions[i].pfn != REGION_PLACEHOLDER)
            win_unmap_to_placeholder(page_va(s, s->regions[i].first_page));
    }
    if (i1 > i0)
        win_coalesce(page_va(s, first), (u64)(end - first) << MEM_PAGE_SHIFT);
    MemRegion merged = {first, REGION_PLACEHOLDER};
    region_replace(s, i0, i1, merged);
    return i0;
}

static void map_run(RangeSlot* s, u32 first, u32 count, u32 pfn) {
    u32 i = region_find(s, first);
    const MemRegion& r = s->regions[i];
    if (r.first_page == first && region_end(s, i) == first + count && r.pfn == pfn)
        return; // already mapped exactly like this
    i = make_placeholder(s, first, first + count);
    win_map(s, page_va(s, first), pfn, count, mapping_protect(s));
    s->regions[i].pfn = pfn;
}

static void unmap_run(RangeSlot* s, u32 first, u32 count) {
    make_placeholder(s, first, first + count);
}

bool mem_query_range(const void* addr, MemRange* out) {
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    if (s)
        *out = s->info;
    ReleaseSRWLockShared(&g_mem.range_lock);
    return s != nullptr;
}

bool mem_backing_block(const void* addr, MemBlock* out) {
    bool ok = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    if (s && (s->info.flags & MEM_RANGE_SECTION)) {
        *out = {s->info.base, s->info.size, s->host}; // the GPU sees the section through our view
        ok = true;
    } else if (s && !(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
        *out = {s->info.base, s->info.size, s->info.base}; // one VirtualAlloc allocation
        ok = true;
    } else if (s) {
        u32 page = (u32)((u64)((const u8*)addr - s->info.base) >> MEM_PAGE_SHIFT);
        u32 index = region_find(s, page);
        const MemRegion* r = s->regions;
        if (r[index].pfn != REGION_PLACEHOLDER) {
            // Neighbouring views continue the block while their frames continue the sequence
            // within the chunk.
            u32 chunk = r[index].pfn / (u32)MEM_CHUNK_PAGES;
            u32 first = index, last = index;
            while (first > 0 && r[first - 1].pfn != REGION_PLACEHOLDER &&
                   r[first - 1].pfn + (r[first].first_page - r[first - 1].first_page) == r[first].pfn &&
                   r[first - 1].pfn / (u32)MEM_CHUNK_PAGES == chunk)
                first--;
            while (last + 1 < s->region_count && r[last + 1].pfn != REGION_PLACEHOLDER &&
                   r[last].pfn + (r[last + 1].first_page - r[last].first_page) == r[last + 1].pfn &&
                   r[last + 1].pfn / (u32)MEM_CHUNK_PAGES == chunk)
                last++;
            out->base = page_va(s, r[first].first_page);
            out->size = (u64)(region_end(s, last) - r[first].first_page) << MEM_PAGE_SHIFT;
            out->host = real_ptr(r[first].pfn);
            ok = true;
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return ok;
}

bool mem_bound_physical_block(const void* addr, u64 size, MemBlock* out) {
    if (!size)
        size = 1;
    u64 start = (u64)addr;
    if (start + size < start)
        return false;
    bool ok = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    if (s && (s->info.flags & MEM_RANGE_PLACEHOLDER) &&
        (const u8*)addr + size <= s->info.base + s->info.size) {
        u64 off = (u64)((const u8*)addr - s->info.base);
        u32 first = (u32)(off >> MEM_PAGE_SHIFT);
        u64 last_u64 = (off + size + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
        u32 total_pages = range_pages(s);
        if (last_u64 > first && last_u64 <= total_pages) {
            u32 last = (u32)last_u64;
            AcquireSRWLockShared(&g_mem.phys_lock);
            u32 real0 = MEM_INVALID_PFN;
            u32 chunk = 0;
            bool contig = true;
            for (u32 p = first; p < last; p++) {
                u32 id = frame_at_locked(s, p);
                u32 real = id != MEM_INVALID_PFN ? g_mem.id_to_real[id] : MEM_INVALID_PFN;
                if (real == MEM_INVALID_PFN) {
                    contig = false;
                    break;
                }
                if (p == first) {
                    real0 = real;
                    chunk = real / (u32)MEM_CHUNK_PAGES;
                } else if (real != real0 + (p - first) || real / (u32)MEM_CHUNK_PAGES != chunk) {
                    contig = false;
                    break;
                }
            }
            if (contig) {
                u32 lo = first, hi = last;
                const u32 max_span = 64; // coalesce up to 4 MiB of contiguous bound frames in O(1)
                while (lo > 0 && hi - lo < max_span && real0 - (first - lo) > 0) {
                    u32 id = frame_at_locked(s, lo - 1);
                    u32 real = id != MEM_INVALID_PFN ? g_mem.id_to_real[id] : MEM_INVALID_PFN;
                    u32 want = real0 - (first - lo) - 1;
                    if (real != want || real / (u32)MEM_CHUNK_PAGES != chunk)
                        break;
                    lo--;
                }
                while (hi < total_pages && hi - lo < max_span) {
                    u32 id = frame_at_locked(s, hi);
                    u32 real = id != MEM_INVALID_PFN ? g_mem.id_to_real[id] : MEM_INVALID_PFN;
                    u32 want = real0 + (hi - first);
                    if (real != want || real / (u32)MEM_CHUNK_PAGES != chunk)
                        break;
                    hi++;
                }
                out->base = page_va(s, lo);
                out->size = (u64)(hi - lo) << MEM_PAGE_SHIFT;
                out->host = real_ptr(real0 - (first - lo));
                ok = true;
            }
            ReleaseSRWLockShared(&g_mem.phys_lock);
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return ok;
}

u8* mem_backing_host_ptr(const void* va, u64 size, bool bind) {
    if (!size)
        return nullptr;
    u64 addr = (u64)va;
    if (addr + size < addr)
        return nullptr;
    if (bind)
        mem_prepare(va, size);
    u8* host = nullptr;
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(va);
    if (s && !(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
        u64 off = (u64)((const u8*)va - s->info.base);
        if (off <= s->info.size && size <= s->info.size - off) {
            u8* base_host = (s->info.flags & MEM_RANGE_SECTION) ? s->host : s->info.base;
            if (bind) {
                host = base_host + off;
            } else {
                u64 first_hp = off / HOST_PAGE;
                u64 last_hp = (off + size + HOST_PAGE - 1) / HOST_PAGE;
                if (range_all_pages_committed(s, first_hp, last_hp))
                    host = base_host + off;
            }
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return host;
}

bool mem_committed_span(const void* addr, u64 lo_in, u64 hi_in, u64 step, u64 max_span, u64* lo_out,
                        u64* hi_out) {
    if (!lo_out || !hi_out || lo_in >= hi_in)
        return false;
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    if (!s || (s->info.flags & MEM_RANGE_PLACEHOLDER)) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        return false;
    }
    u64 base = (u64)s->info.base;
    u64 end = base + s->info.size;
    u64 lo = lo_in > base ? lo_in : base;
    u64 hi = hi_in < end ? hi_in : end;
    if (lo >= hi) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        return false;
    }
    if (!step)
        step = LAZY_COMMIT_GRANULE;
    // Saturating align: a step within one host page of 2^64 would wrap ALIGN_UP back to a tiny step.
    const u64 max_stepped = ~0ull & ~((u64)HOST_PAGE - 1);
    step = step > max_stepped ? max_stepped : ALIGN_UP(step, (u64)HOST_PAGE);
    u64 cap = max_span > (hi - lo) ? max_span : (hi - lo);
    // One expansion rule for every range: step-sized slices, host-page aligned, until the cap, a
    // range end, or an uncommitted slice. range_all_pages_committed answers at once for a fully
    // committed range, so those expand by the same steps instead of filling the cap in one go.
    // Each slice is checked once; slices in either direction are disjoint.
    while (lo > base && (hi - lo) < cap) {
        u64 max_step = ALIGN_DOWN(cap - (hi - lo), (u64)HOST_PAGE);
        if (!max_step)
            break;
        u64 back = lo - base;
        u64 delta = back < step ? back : step;
        if (delta > max_step)
            delta = max_step;
        u64 next_lo = lo - delta;
        u64 first_hp = (next_lo - base) / HOST_PAGE;
        u64 last_hp = (lo - base + HOST_PAGE - 1) / HOST_PAGE;
        if (!range_all_pages_committed(s, first_hp, last_hp))
            break;
        lo = next_lo;
    }
    while (hi < end && (hi - lo) < cap) {
        u64 max_step = ALIGN_DOWN(cap - (hi - lo), (u64)HOST_PAGE);
        if (!max_step)
            break;
        u64 fwd = end - hi;
        u64 delta = fwd < step ? fwd : step;
        if (delta > max_step)
            delta = max_step;
        u64 next_hi = hi + delta;
        u64 first_hp = (hi - base) / HOST_PAGE;
        u64 last_hp = (next_hi - base + HOST_PAGE - 1) / HOST_PAGE;
        if (!range_all_pages_committed(s, first_hp, last_hp))
            break;
        hi = next_hi;
    }
    *lo_out = lo;
    *hi_out = hi;
    ReleaseSRWLockShared(&g_mem.range_lock);
    return true;
}

// --- where frames are mapped ---------------------------------------------------------------------

// Frame `id` is now mapped at `va` too. Range lock held exclusively.
static void note_mapped(u32 id, u64 va) {
    if (!g_mem.frame_va[id]) {
        g_mem.frame_va[id] = va;
        return;
    }
    u32 node = g_mem.alias_free;
    if (node != ALIAS_NONE) {
        g_mem.alias_free = g_mem.alias_nodes[node].next;
    } else {
        if (g_mem.alias_slots == g_mem.alias_capacity) {
            u32 capacity = g_mem.alias_capacity ? g_mem.alias_capacity * 2 : 1024;
            FrameAliasNode* grown =
                (FrameAliasNode*)realloc(g_mem.alias_nodes, (usize)capacity * sizeof(FrameAliasNode));
            if (!grown)
                FATAL("out of memory tracking where frames are mapped");
            g_mem.alias_nodes = grown;
            g_mem.alias_capacity = capacity;
        }
        node = g_mem.alias_slots++;
    }
    g_mem.alias_nodes[node] = {va, g_mem.frame_alias_head[id]};
    g_mem.frame_alias_head[id] = node;
    g_mem.alias_count++;
}

// Frame `id` is no longer mapped at `va`. Range lock held exclusively.
static void note_unmapped(u32 id, u64 va) {
    if (g_mem.frame_va[id] == va) {
        // The first further address, if any, becomes the first.
        u32 head = g_mem.frame_alias_head[id];
        if (head != ALIAS_NONE) {
            g_mem.frame_va[id] = g_mem.alias_nodes[head].va;
            g_mem.frame_alias_head[id] = g_mem.alias_nodes[head].next;
            g_mem.alias_nodes[head].next = g_mem.alias_free;
            g_mem.alias_free = head;
            g_mem.alias_count--;
        } else {
            g_mem.frame_va[id] = 0;
        }
        return;
    }
    u32* link = &g_mem.frame_alias_head[id];
    while (*link != ALIAS_NONE) {
        u32 cur = *link;
        if (g_mem.alias_nodes[cur].va == va) {
            *link = g_mem.alias_nodes[cur].next;
            g_mem.alias_nodes[cur].next = g_mem.alias_free;
            g_mem.alias_free = cur;
            g_mem.alias_count--;
            return;
        }
        link = &g_mem.alias_nodes[cur].next;
    }
}

bool mem_frames_at(const void* va, u64 count, u64* pfns) {
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(va);
    u64 first = s ? (u64)((const u8*)va - s->info.base) >> MEM_PAGE_SHIFT : 0;
    bool ok = s && (s->info.flags & MEM_RANGE_PLACEHOLDER) && first + count <= range_pages(s);
    if (ok) {
        AcquireSRWLockShared(&g_mem.phys_lock);
        for (u64 i = 0; i < count; i++) {
            u32 id = frame_at_locked(s, (u32)(first + i));
            pfns[i] = id == MEM_INVALID_PFN ? MEM_INVALID_PFN : (u64)id << MEM_PAGE_NUMBER_SHIFT;
        }
        ReleaseSRWLockShared(&g_mem.phys_lock);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return ok;
}

static const u8* next_range_base_locked(const u8* p, const u8* end) {
    u32 lo = 0, hi = g_mem.range_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_mem.ranges[mid].info.base <= p)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < g_mem.range_count && g_mem.ranges[lo].info.base < end)
        return g_mem.ranges[lo].info.base;
    return end;
}

bool mem_is_mapped(const void* addr, u64 size) {
    const u8* p = (const u8*)addr;
    const u8* end = p + size;
    bool ok = true;
    AcquireSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.phys_lock);
    while (ok && p < end) {
        RangeSlot* s = find_range_locked(p);
        if (!s) {
            ok = false;
            break;
        }
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
            u32 first = (u32)((u64)(p - s->info.base) >> MEM_PAGE_SHIFT);
            u32 last = (u32)(((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
            u32 page = first;
            for (u32 r = region_find(s, first); ok && page < last; r++) {
                u32 reg_end = region_end(s, r);
                u32 seg_end = reg_end < last ? reg_end : last;
                if (s->regions[r].pfn == REGION_PLACEHOLDER) {
                    if (!s->pending) {
                        ok = false;
                        break;
                    }
                    for (u32 pg = page; pg < seg_end; pg++) {
                        if (s->pending[pg] == MEM_INVALID_PFN) {
                            ok = false;
                            break;
                        }
                    }
                }
                page = seg_end;
            }
        }
        p = stop;
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    return ok;
}

bool mem_any_mapped(const void* addr, u64 size) {
    if (!size)
        return false;
    const u8* p = (const u8*)addr;
    const u8* end = p + size;
    bool any = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.phys_lock);
    while (!any && p < end) {
        RangeSlot* s = find_range_locked(p);
        if (!s) {
            p = next_range_base_locked(p, end);
            continue;
        }
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            any = true;
            break;
        }
        u32 first = (u32)((u64)(p - s->info.base) >> MEM_PAGE_SHIFT);
        u32 last = (u32)(((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
        u32 page = first;
        for (u32 r = region_find(s, first); !any && page < last; r++) {
            u32 reg_end = region_end(s, r);
            u32 seg_end = reg_end < last ? reg_end : last;
            if (s->regions[r].pfn != REGION_PLACEHOLDER) {
                any = true;
                break;
            }
            if (s->pending) {
                for (u32 pg = page; pg < seg_end; pg++) {
                    if (s->pending[pg] != MEM_INVALID_PFN) {
                        any = true;
                        break;
                    }
                }
            }
            page = seg_end;
        }
        p = stop;
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    return any;
}

static void bitmap_set_range(u64* bm, u64 lo, u64 hi) {
    while (lo < hi) {
        u64 word = lo >> 6;
        u32 bit = (u32)(lo & 63);
        u64 rem = hi - lo;
        u32 width = (u32)(rem < (64u - bit) ? rem : (64u - bit));
        u64 mask = width == 64 ? ~0ull : (((1ull << width) - 1ull) << bit);
        bm[word] |= mask;
        lo += width;
    }
}

u64 mem_mapped_pages(const void* addr, u64 size, u64* bitmap) {
    if (!size)
        return 0;
    const u8* base = (const u8*)ALIGN_DOWN((u64)addr, MEM_PAGE_SIZE);
    const u8* p = (const u8*)addr;
    const u8* end = p + size;
    u64 page_count = ((u64)(end - base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
    u64 words = (page_count + 63) >> 6;
    memset(bitmap, 0, (usize)(words * sizeof(u64)));
    u64 mapped = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.phys_lock);
    while (p < end) {
        RangeSlot* s = find_range_locked(p);
        if (!s) {
            p = next_range_base_locked(p, end);
            continue;
        }
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        u64 bm_offset = (u64)(p - base) >> MEM_PAGE_SHIFT;
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            u64 hi;
            if (stop == end || (((u64)stop) & (MEM_PAGE_SIZE - 1)) == 0)
                hi = ((u64)(stop - base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
            else
                hi = (u64)(stop - base) >> MEM_PAGE_SHIFT;
            if (hi > bm_offset) {
                bitmap_set_range(bitmap, bm_offset, hi);
                mapped += hi - bm_offset;
            }
            p = stop < end ? (const u8*)ALIGN_UP((u64)stop, MEM_PAGE_SIZE) : stop;
            continue;
        }
        u32 first = (u32)((u64)(p - s->info.base) >> MEM_PAGE_SHIFT);
        u32 last = (u32)(((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
        u32 page = first;
        for (u32 r = region_find(s, first); page < last; r++) {
            u32 reg_end = region_end(s, r);
            u32 seg_end = reg_end < last ? reg_end : last;
            if (s->regions[r].pfn != REGION_PLACEHOLDER) {
                u64 lo = bm_offset + (u64)(page - first);
                u64 hi = bm_offset + (u64)(seg_end - first);
                bitmap_set_range(bitmap, lo, hi);
                mapped += hi - lo;
            } else if (s->pending) {
                for (u32 pg = page; pg < seg_end; pg++) {
                    if (s->pending[pg] != MEM_INVALID_PFN) {
                        u64 bit = bm_offset + (u64)(pg - first);
                        bitmap[bit >> 6] |= 1ull << (bit & 63);
                        mapped++;
                    }
                }
            }
            page = seg_end;
        }
        p = stop;
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    return mapped;
}

enum CopyRunKind : u8 {
    COPY_RUN_SKIP = 0,
    COPY_RUN_ZERO = 1,
    COPY_RUN_COPY = 2,
    COPY_RUN_FRAME, // straight from the frame's own memory (bound, nothing tracking it): no backing needed
};

struct CopyRun {
    u64 offset;
    u64 len;
    CopyRunKind kind;
    bool need_prepare;
    const u8* frame; // COPY_RUN_FRAME: where the run starts in frame memory
};

static bool push_copy_run(CopyRun* runs, u32* count, u32 cap, u64 offset, u64 len, CopyRunKind kind,
                          bool need_prepare, const u8* frame = nullptr) {
    if (!len)
        return true;
    if (*count) {
        CopyRun& prev = runs[*count - 1];
        if (prev.kind == kind && prev.need_prepare == need_prepare && prev.offset + prev.len == offset &&
            (kind != COPY_RUN_FRAME || prev.frame + prev.len == frame)) {
            prev.len += len;
            return true;
        }
    }
    if (*count == cap)
        return false;
    runs[(*count)++] = {offset, len, kind, need_prepare, frame};
    return true;
}

static u32 collect_copy_runs(const u8* start_ptr, const u8** at_io, const u8* end, CopyRunKind unmapped_kind,
                             CopyRun* runs, u32 cap) {
    const u8* at = *at_io;
    u32 run_count = 0;
    u64 direct_bytes = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.phys_lock);
    while (at < end) {
        RangeSlot* s = find_range_locked(at);
        if (!s) {
            const u8* stop = next_range_base_locked(at, end);
            if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), (u64)(stop - at), unmapped_kind,
                               false))
                break;
            at = stop;
            continue;
        }
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            bool lazy = (s->info.flags & MEM_RANGE_LAZY) != 0;
            if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), (u64)(stop - at), COPY_RUN_COPY,
                               lazy))
                break;
            at = stop;
            continue;
        }
        u32 first = (u32)((u64)(at - s->info.base) >> MEM_PAGE_SHIFT);
        u32 last = (u32)(((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
        bool full = false;
        u32 page = first;
        for (u32 r = region_find(s, first); at < stop && page < last && !full; r++) {
            u32 reg_end = region_end(s, r);
            u32 seg_end = reg_end < last ? reg_end : last;
            const u8* seg_stop = s->info.base + ((u64)seg_end << MEM_PAGE_SHIFT);
            if (seg_stop > stop)
                seg_stop = stop;
            if (s->regions[r].pfn != REGION_PLACEHOLDER) {
                for (u32 pg = page; pg < seg_end && at < stop; pg++) {
                    const u8* p_stop = s->info.base + ((u64)(pg + 1) << MEM_PAGE_SHIFT);
                    if (p_stop > stop)
                        p_stop = stop;
                    u32 real = s->regions[r].pfn + (pg - s->regions[r].first_page);
                    u32 id = g_mem.real_to_id[real];
                    if (id == MEM_INVALID_PFN || !tracking_frame_taken(id)) {
                        // Read through permanent frame memory (g_mem.linear) so a concurrent
                        // mem_unmap_physical on this placeholder range cannot fault after locks drop.
                        u64 page_off = (u64)(at - s->info.base) & (MEM_PAGE_SIZE - 1);
                        u64 chunk = (u64)(p_stop - at);
                        if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), chunk,
                                           COPY_RUN_FRAME, false, real_ptr(real) + page_off)) {
                            full = true;
                            break;
                        }
                        at = p_stop;
                        direct_bytes += chunk;
                        if (direct_bytes >= MiB(1)) {
                            full = true;
                            break;
                        }
                        continue;
                    }
                    if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), (u64)(p_stop - at),
                                       COPY_RUN_COPY, false)) {
                        full = true;
                        break;
                    }
                    at = p_stop;
                }
                page = seg_end;
                continue;
            }
            if (!s->pending) {
                if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), (u64)(seg_stop - at),
                                   unmapped_kind, false)) {
                    full = true;
                    break;
                }
                at = seg_stop;
                page = seg_end;
                continue;
            }
            for (u32 pg = page; pg < seg_end && at < stop; pg++) {
                const u8* p_stop = s->info.base + ((u64)(pg + 1) << MEM_PAGE_SHIFT);
                if (p_stop > stop)
                    p_stop = stop;
                u32 id = s->pending[pg];
                CopyRunKind kind;
                bool need_prep = false;
                if (id == MEM_INVALID_PFN) {
                    kind = unmapped_kind;
                } else if (g_mem.id_to_real[id] == MEM_INVALID_PFN) {
                    kind = COPY_RUN_ZERO;
                } else {
                    u32 real = g_mem.id_to_real[id];
                    if (!tracking_frame_taken(id)) {
                        // Copied once the locks are released (frame memory stays mapped for the
                        // process: a frame freed meanwhile only reads stale).
                        u64 page_off = (u64)(at - s->info.base) & (MEM_PAGE_SIZE - 1);
                        u64 chunk = (u64)(p_stop - at);
                        if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), chunk,
                                           COPY_RUN_FRAME, false, real_ptr(real) + page_off)) {
                            full = true;
                            break;
                        }
                        at = p_stop;
                        direct_bytes += chunk;
                        if (direct_bytes >= MiB(1)) {
                            full = true;
                            break;
                        }
                        continue;
                    }
                    kind = COPY_RUN_COPY;
                    need_prep = true;
                }
                if (!push_copy_run(runs, &run_count, cap, (u64)(at - start_ptr), (u64)(p_stop - at), kind,
                                   need_prep)) {
                    full = true;
                    break;
                }
                at = p_stop;
            }
            page = seg_end;
        }
        if (full)
            break;
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    *at_io = at;
    return run_count;
}

// Non-temporal AVX2 streaming helpers for write-combined (WC) upload rings. Avoids MSVC CRT
// `rep movsb` / RFO cache-line penalties on WC staging buffers while remaining coherent after sfence.
void mem_copy_wc_nofence(void* dst, const void* src, u64 size) {
#if defined(__AVX2__)
    if (size < 128) {
        memcpy(dst, src, (usize)size);
        return;
    }
    u8* d = (u8*)dst;
    const u8* s = (const u8*)src;
    u64 mis = (uintptr_t)d & 31u;
    if (mis) {
        u64 head = 32u - mis;
        memcpy(d, s, (usize)head);
        d += head;
        s += head;
        size -= head;
    }
    while (size >= 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)s);
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(s + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(s + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(s + 96));
        _mm256_stream_si256((__m256i*)d, v0);
        _mm256_stream_si256((__m256i*)(d + 32), v1);
        _mm256_stream_si256((__m256i*)(d + 64), v2);
        _mm256_stream_si256((__m256i*)(d + 96), v3);
        d += 128;
        s += 128;
        size -= 128;
    }
    while (size >= 32) {
        _mm256_stream_si256((__m256i*)d, _mm256_loadu_si256((const __m256i*)s));
        d += 32;
        s += 32;
        size -= 32;
    }
    if (size)
        memcpy(d, s, (usize)size);
#else
    memcpy(dst, src, (usize)size);
#endif
}

static void mem_zero_wc_nofence(void* dst, u64 size) {
#if defined(__AVX2__)
    if (size < 128) {
        memset(dst, 0, (usize)size);
        return;
    }
    u8* d = (u8*)dst;
    u64 mis = (uintptr_t)d & 31u;
    if (mis) {
        u64 head = 32u - mis;
        memset(d, 0, (usize)head);
        d += head;
        size -= head;
    }
    __m256i z = _mm256_setzero_si256();
    while (size >= 128) {
        _mm256_stream_si256((__m256i*)d, z);
        _mm256_stream_si256((__m256i*)(d + 32), z);
        _mm256_stream_si256((__m256i*)(d + 64), z);
        _mm256_stream_si256((__m256i*)(d + 96), z);
        d += 128;
        size -= 128;
    }
    while (size >= 32) {
        _mm256_stream_si256((__m256i*)d, z);
        d += 32;
        size -= 32;
    }
    if (size)
        memset(d, 0, (usize)size);
#else
    memset(dst, 0, (usize)size);
#endif
}

void mem_wc_fence() {
#if defined(__AVX2__)
    _mm_sfence();
#endif
}

void mem_copy_wc(void* dst, const void* src, u64 size) {
    if (!size)
        return;
    mem_copy_wc_nofence(dst, src, size);
    if (size >= 128)
        mem_wc_fence();
}

void mem_copy_mapped(u8* dst, const void* src, u64 size, bool zero_unmapped, bool fence) {
    if (!size)
        return;
    const u8* start_ptr = (const u8*)src;
    const u8* at = start_ptr;
    const u8* end = start_ptr + size;
    CopyRunKind unmapped_kind = zero_unmapped ? COPY_RUN_ZERO : COPY_RUN_SKIP;
    CopyRun runs[64];
    bool used_nt = false;

    while (at < end) {
        u32 run_count = collect_copy_runs(start_ptr, &at, end, unmapped_kind, runs, ARRAY_COUNT(runs));
        for (u32 i = 0; i < run_count; i++) {
            const CopyRun& r = runs[i];
            if (r.kind == COPY_RUN_COPY) {
                if (r.need_prepare)
                    mem_prepare(start_ptr + r.offset, r.len);
                mem_copy_wc_nofence(dst + r.offset, start_ptr + r.offset, r.len);
                if (r.len >= 128)
                    used_nt = true;
            } else if (r.kind == COPY_RUN_ZERO) {
                mem_zero_wc_nofence(dst + r.offset, r.len);
                if (r.len >= 128)
                    used_nt = true;
            } else if (r.kind == COPY_RUN_FRAME) {
                mem_copy_wc_nofence(dst + r.offset, r.frame, r.len);
                if (r.len >= 128)
                    used_nt = true;
            }
        }
    }
#if defined(__AVX2__)
    if (fence && used_nt)
        _mm_sfence();
#else
    (void)fence;
    (void)used_nt;
#endif
}

void mem_copy_mapped_2d(u8* dst, u64 dst_pitch, const void* src, u64 src_pitch, u64 row_bytes, u32 rows,
                        bool zero_unmapped, bool fence) {
    if (!rows || !row_bytes || !src_pitch)
        return;
    if (row_bytes > src_pitch)
        row_bytes = src_pitch;
    if (src_pitch == dst_pitch && row_bytes == src_pitch) {
        mem_copy_mapped(dst, src, (u64)rows * src_pitch, zero_unmapped, fence);
        return;
    }
    const u8* start_ptr = (const u8*)src;
    const u8* at = start_ptr;
    const u8* end = start_ptr + (u64)(rows - 1) * src_pitch + row_bytes;
    CopyRunKind unmapped_kind = zero_unmapped ? COPY_RUN_ZERO : COPY_RUN_SKIP;
    CopyRun runs[64];
    bool used_nt = false;

    while (at < end) {
        u32 run_count = collect_copy_runs(start_ptr, &at, end, unmapped_kind, runs, ARRAY_COUNT(runs));
        for (u32 i = 0; i < run_count; i++) {
            const CopyRun& r = runs[i];
            if (r.kind == COPY_RUN_SKIP)
                continue;
            if (r.kind == COPY_RUN_COPY && r.need_prepare)
                mem_prepare(start_ptr + r.offset, r.len);
            u64 off = r.offset;
            u64 run_end = r.offset + r.len;
            u64 row = off / src_pitch;
            u64 col = off % src_pitch;
            if (col == 0 && row < rows && run_end - off >= src_pitch) {
                u64 full_rows = (run_end - off) / src_pitch;
                if (full_rows > (u64)rows - row)
                    full_rows = (u64)rows - row;
                u8* d = dst + row * dst_pitch;
                if (r.kind == COPY_RUN_COPY) {
                    const u8* s = start_ptr + off;
                    for (u64 i_row = 0; i_row < full_rows; i_row++) {
                        mem_copy_wc_nofence(d, s, row_bytes);
                        d += dst_pitch;
                        s += src_pitch;
                    }
                } else if (r.kind == COPY_RUN_ZERO) {
                    for (u64 i_row = 0; i_row < full_rows; i_row++) {
                        mem_zero_wc_nofence(d, row_bytes);
                        d += dst_pitch;
                    }
                } else {
                    const u8* s = r.frame + (off - r.offset);
                    for (u64 i_row = 0; i_row < full_rows; i_row++) {
                        mem_copy_wc_nofence(d, s, row_bytes);
                        d += dst_pitch;
                        s += src_pitch;
                    }
                }
                if (row_bytes >= 128)
                    used_nt = true;
                row += full_rows;
                off += full_rows * src_pitch;
            }
            while (off < run_end && row < rows) {
                if (col >= row_bytes) {
                    u64 skip = src_pitch - col;
                    off += skip;
                    row++;
                    col = 0;
                    continue;
                }
                u64 row_rem = row_bytes - col;
                u64 run_rem = run_end - off;
                u64 take = row_rem < run_rem ? row_rem : run_rem;
                u8* d = dst + row * dst_pitch + col;
                if (r.kind == COPY_RUN_COPY)
                    mem_copy_wc_nofence(d, start_ptr + off, take);
                else if (r.kind == COPY_RUN_ZERO)
                    mem_zero_wc_nofence(d, take);
                else
                    mem_copy_wc_nofence(d, r.frame + (off - r.offset), take);
                if (take >= 128)
                    used_nt = true;
                off += take;
                col += take;
                if (col >= src_pitch) {
                    row++;
                    col = 0;
                }
            }
        }
    }
#if defined(__AVX2__)
    if (fence && used_nt)
        _mm_sfence();
#else
    (void)fence;
    (void)used_nt;
#endif
}

bool mem_any_pending(const void* addr, u64 size) {
    const u8* p = (const u8*)addr;
    const u8* end = p + size;
    bool any = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.phys_lock);
    while (!any && p < end) {
        RangeSlot* s = find_range_locked(p);
        if (!s)
            break;
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        if ((s->info.flags & MEM_RANGE_PLACEHOLDER) && s->pending) {
            u32 first = (u32)((u64)(p - s->info.base) >> MEM_PAGE_SHIFT);
            u32 last = (u32)(((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
            // A page waits for its first touch here even when its frame is bound already (written
            // through another address that shows it): only an unbound frame reads as zero.
            for (u32 page = first; !any && page < last; page++) {
                u32 id = s->pending[page];
                any = id != MEM_INVALID_PFN && g_mem.id_to_real[id] == MEM_INVALID_PFN;
            }
        }
        p = stop;
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    return any;
}

void mem_add_mapping_listener(MemMappingListener listener) {
    long n = g_mem.mapping_listener_count;
    if (n == MAX_MAPPING_LISTENERS)
        FATAL("too many memory mapping listeners");
    g_mem.mapping_listeners[n] = listener;
    InterlockedExchange(&g_mem.mapping_listener_count, n + 1); // publishes the entry
}

static void notify_mappings_changed(const MemChange* changes, u32 count) {
    if (!count)
        return;
    tracking_mapping_changed(changes, count); // other frames there now
    long n = g_mem.mapping_listener_count;
    for (long i = 0; i < n; i++)
        g_mem.mapping_listeners[i](changes, count);
}

static void notify_mapping_changed(const u8* base, u64 size) {
    MemChange change = {base, size};
    notify_mappings_changed(&change, 1);
}

bool mem_is_tracked(const void* addr) {
    MemRange r;
    return mem_query_range(addr, &r);
}

void mem_set_range_protect(const void* addr, u32 protect) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    if (RangeSlot* s = find_range_locked(addr)) {
        s->info.protect = protect;
        // A range reserved without access and given some later is the CPU's too from now on.
        if ((protect & 0xFF) != PAGE_NOACCESS && (protect & 0xFF) != 0)
            s->info.flags |= MEM_RANGE_CPU_ACCESS;
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
}

void mem_set_range_owns_pages(const void* addr) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    if (s && (s->info.flags & MEM_RANGE_PLACEHOLDER))
        s->info.flags |= MEM_RANGE_OWNS_PAGES;
    ReleaseSRWLockExclusive(&g_mem.range_lock);
}

// Marks host pages in [lo_va, hi_va) committed in `s->committed`. Range lock held exclusively.
static void range_mark_committed(RangeSlot* s, u64 lo_va, u64 hi_va) {
    if (s->all_committed || (s->info.flags & MEM_RANGE_PLACEHOLDER))
        return;
    u64 base = (u64)s->info.base;
    u64 end = base + s->info.size;
    u64 lo = lo_va > base ? ALIGN_DOWN(lo_va, (u64)HOST_PAGE) : base;
    u64 hi = hi_va < end ? ALIGN_UP(hi_va, (u64)HOST_PAGE) : end;
    if (lo >= hi)
        return;
    u64 total_hp = range_host_pages(s);
    u64 first_hp = (lo - base) / HOST_PAGE;
    u64 last_hp = (hi - base) / HOST_PAGE;
    if (first_hp == 0 && last_hp >= total_hp) {
        free(s->committed);
        s->committed = nullptr;
        s->all_committed = true;
        return;
    }
    if (!s->committed) {
        s->committed = (u64*)calloc((usize)((total_hp + 63) / 64), sizeof(u64));
        if (!s->committed)
            FATAL("out of memory tracking committed pages");
    }
    u64 p = first_hp;
    while (p < last_hp) {
        u64 word = p >> 6;
        u32 bit = (u32)(p & 63);
        u64 rem = last_hp - p;
        u32 run = (u32)(rem < (64u - bit) ? rem : (64u - bit));
        u64 mask = run == 64 ? ~0ull : (((1ull << run) - 1ull) << bit);
        s->committed[word] |= mask;
        p += run;
    }
}

// Marks host pages in [lo_va, hi_va) decommitted in `s->committed`. Range lock held exclusively.
static void range_mark_decommitted(RangeSlot* s, u64 lo_va, u64 hi_va) {
    if (s->info.flags & MEM_RANGE_PLACEHOLDER)
        return;
    u64 base = (u64)s->info.base;
    u64 end = base + s->info.size;
    u64 lo = lo_va > base ? ALIGN_DOWN(lo_va, (u64)HOST_PAGE) : base;
    u64 hi = hi_va < end ? ALIGN_UP(hi_va, (u64)HOST_PAGE) : end;
    if (lo >= hi)
        return;
    u64 total_hp = range_host_pages(s);
    u64 first_hp = (lo - base) / HOST_PAGE;
    u64 last_hp = (hi - base) / HOST_PAGE;
    if (s->all_committed) {
        u64 words = (total_hp + 63) / 64;
        s->committed = (u64*)malloc((usize)words * sizeof(u64));
        if (!s->committed)
            FATAL("out of memory tracking committed pages");
        memset(s->committed, 0xFF, (usize)words * sizeof(u64));
        if (total_hp & 63)
            s->committed[words - 1] = (1ull << (total_hp & 63)) - 1ull;
        s->all_committed = false;
    }
    if (!s->committed)
        return;
    u64 p = first_hp;
    while (p < last_hp) {
        u64 word = p >> 6;
        u32 bit = (u32)(p & 63);
        u64 rem = last_hp - p;
        u32 run = (u32)(rem < (64u - bit) ? rem : (64u - bit));
        u64 mask = run == 64 ? ~0ull : (((1ull << run) - 1ull) << bit);
        s->committed[word] &= ~mask;
        p += run;
    }
}

// Publishes a fully initialized range in sorted base-address order. `regions` and `anchors`
// (placeholder ranges only) are owned by the range from here on.
static void add_range(u8* base, u64 size, u32 flags, u32 protect, u64 xflags, MemRegion* regions,
                      u32* anchors, HANDLE section = nullptr, u8* host = nullptr, bool all_committed = false,
                      u64 initial_committed_bytes = 0) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    if (g_mem.range_count >= MAX_RANGES) {
        ReleaseSRWLockExclusive(&g_mem.range_lock);
        FATAL("too many memory ranges");
    }
    u32 lo = 0, hi = g_mem.range_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_mem.ranges[mid].info.base < base)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < g_mem.range_count)
        memmove(&g_mem.ranges[lo + 1], &g_mem.ranges[lo], (g_mem.range_count - lo) * sizeof(RangeSlot));
    g_mem.range_count++;
    RangeSlot& s = g_mem.ranges[lo];
    s.info.base = base;
    s.info.size = size;
    s.info.flags = flags;
    s.info.protect = protect;
    s.info.xflags = xflags;
    s.va_generation = mem_va_next_generation();
    s.va_host_generation = 0;
    s.regions = regions;
    s.region_count = regions ? 1 : 0;
    s.region_capacity = regions ? 1 : 0;
    s.anchors = anchors;
    s.pending = nullptr;
    s.section = section;
    s.host = host;
    // The slot may have held a range moved elsewhere on release, which owns these now.
    s.watch_counts = nullptr;
    s.gpu_read_only = nullptr;
    s.committed = nullptr;
    s.all_committed = all_committed;
    s.shift = 0;
    s.custom_protect = false;
    if (!all_committed && initial_committed_bytes)
        range_mark_committed(&s, (u64)base, (u64)base + initial_committed_bytes);
    // Published now: reserve (and the initial commit, where the caller committed up front) carry
    // this lifetime's generation, still under the range lock so release cannot interleave.
    mem_va_append(s.va_generation, (u64)base, size, mem_va_category_from_flags(flags), MEM_VA_RESERVE,
                  flags);
    if (all_committed)
        mem_va_append(s.va_generation, (u64)base, size, mem_va_category_from_flags(flags), MEM_VA_COMMIT,
                      flags);
    else if (initial_committed_bytes)
        mem_va_append(s.va_generation, (u64)base, initial_committed_bytes,
                      mem_va_category_from_flags(flags), MEM_VA_COMMIT, flags);
    if (host) {
        // The host view is a second mapping of the same section at a different VA, with its own
        // lifetime: pages committed through the title view are committed through it too.
        s.va_host_generation = mem_va_next_generation();
        mem_va_append(s.va_host_generation, (u64)host, size, MEM_VA_CAT_SECTION, MEM_VA_RESERVE, flags);
        if (all_committed)
            mem_va_append(s.va_host_generation, (u64)host, size, MEM_VA_CAT_SECTION, MEM_VA_COMMIT, flags);
        else if (initial_committed_bytes)
            mem_va_append(s.va_host_generation, (u64)host, initial_committed_bytes, MEM_VA_CAT_SECTION,
                          MEM_VA_COMMIT, flags);
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    // A view can outlive a reservation. If a flush ran while the address was free,
    // its pinned GPU pages still read as unmapped zeros. Publish the new backing
    // before returning the address; placeholders get notified when mapped instead.
    if ((flags & (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER)) == MEM_RANGE_GPU)
        notify_mapping_changed(base, size);
}

// --- GPU protection ------------------------------------------------------------------------------------

static MemProtectionListener volatile g_gpu_protection_listener;

void mem_set_gpu_protection_listener(MemProtectionListener listener) {
    g_gpu_protection_listener = listener;
}

void mem_set_gpu_protection(const void* base, u64 size, bool read_only) {
    u64 start = 0, end = 0;
    bool changed = false, mapped = false;
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    RangeSlot* s = find_range_locked(base);
    if (s) {
        // A page another piece shares stays writable unless all of it is read-only: read-only pieces cover
        // only their whole pages (and the range's last page past their end, which holds nothing else),
        // writable ones every page they touch.
        u64 range_end = (u64)s->info.base + s->info.size;
        u64 lo = read_only ? ALIGN_UP((u64)base, MEM_PAGE_SIZE) : ALIGN_DOWN((u64)base, MEM_PAGE_SIZE);
        u64 hi = ALIGN_UP((u64)base + size, MEM_PAGE_SIZE);
        if (read_only && hi < range_end)
            hi = ALIGN_DOWN((u64)base + size, MEM_PAGE_SIZE);
        hi = hi < range_end ? hi : range_end;
        lo = lo < hi ? lo : hi;
        u32 first = (u32)((lo - (u64)s->info.base) >> MEM_PAGE_SHIFT);
        u32 last = hi > lo ? (u32)((hi - (u64)s->info.base) >> MEM_PAGE_SHIFT) : first; // exclusive
        if (read_only && !s->gpu_read_only && last > first) {
            s->gpu_read_only = (u64*)calloc(((u64)range_pages(s) + 63) / 64, sizeof(u64));
            if (!s->gpu_read_only)
                FATAL("out of memory tracking GPU protection");
        }
        if (read_only && last > first)
            s->info.flags |= MEM_RANGE_GPU_READ_ONLY;
        for (u32 p = first; s->gpu_read_only && p < last; p++) {
            if (bit_get(s->gpu_read_only, p) == read_only)
                continue;
            if (read_only)
                bit_set(s->gpu_read_only, p);
            else
                bit_clear(s->gpu_read_only, p);
            if (!changed)
                start = (u64)page_va(s, p);
            end = (u64)page_va(s, p) + MEM_PAGE_SIZE;
            changed = true;
        }
        // In a placeholder range the GPU reaches only pages with frames mapped (titles give pieces their
        // protection before mapping frames into them); in other ranges, any page.
        if (changed && (s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            AcquireSRWLockShared(&g_mem.phys_lock);
            for (u64 va = start; !mapped && va < end; va += MEM_PAGE_SIZE)
                mapped =
                    frame_at_locked(s, (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT)) != MEM_INVALID_PFN;
            ReleaseSRWLockShared(&g_mem.phys_lock);
        } else {
            mapped = changed;
        }
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    MemProtectionListener listener = g_gpu_protection_listener;
    if (mapped && listener)
        listener((const u8*)start, end - start);
}

bool mem_gpu_read_only(const void* addr) {
    AcquireSRWLockShared(&g_mem.range_lock);
    RangeSlot* s = find_range_locked(addr);
    bool read_only = s && s->gpu_read_only &&
                     bit_get(s->gpu_read_only, (u64)((const u8*)addr - s->info.base) >> MEM_PAGE_SHIFT);
    ReleaseSRWLockShared(&g_mem.range_lock);
    return read_only;
}

static void fill_address_requirements(const MemAddressLimits& limits, MEM_ADDRESS_REQUIREMENTS* req) {
    memset(req, 0, sizeof(*req));
    req->LowestStartingAddress = (PVOID)ALIGN_UP(limits.lowest, MEM_PAGE_SIZE);
    if (limits.highest)
        req->HighestEndingAddress = (PVOID)(ALIGN_DOWN(limits.highest + 1, MEM_PAGE_SIZE) - 1);
    req->Alignment = limits.alignment > MEM_PAGE_SIZE ? limits.alignment : 0;
}

void* mem_reserve_placeholder(u64 size, const MemAddressLimits& limits, u32 range_flags, u32 protect,
                              u64 xflags) {
    size = ALIGN_UP(size, MEM_PAGE_SIZE);
    if (size == 0 || (size >> MEM_PAGE_SHIFT) > 0xFFFFFFFFull) {
        LOG_E("memory", "placeholder reservation of 0x%llx bytes is not supported", size);
        return nullptr;
    }
    MemRegion* regions = (MemRegion*)malloc(sizeof(MemRegion));
    u64 slices = ((size >> MEM_PAGE_SHIFT) + REGION_PAGES - 1) / REGION_PAGES;
    u32* anchors = (u32*)malloc(slices * sizeof(u32));
    if (!regions || !anchors)
        FATAL("out of memory tracking mappings");
    regions[0].first_page = 0;
    regions[0].pfn = REGION_PLACEHOLDER;
    memset(anchors, 0xFF, slices * sizeof(u32));

    MEM_ADDRESS_REQUIREMENTS req;
    fill_address_requirements(limits, &req);
    MEM_EXTENDED_PARAMETER param = {};
    param.Type = MemExtendedParameterAddressRequirements;
    param.Pointer = &req;
    u8* base = (u8*)g_mem.virtual_alloc2(GetCurrentProcess(), nullptr, size,
                                         MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, &param, 1);
    if (!base) {
        LOG_E("memory", "placeholder reservation of %llu MiB failed (%lu)", size >> 20, GetLastError());
        free(regions);
        free(anchors);
        return nullptr;
    }
    add_range(base, size, range_flags | MEM_RANGE_PLACEHOLDER, protect, xflags, regions, anchors);
    LOG_I("memory", "placeholder range %p..%p (%llu MiB)%s", base, base + size, size >> 20,
          (range_flags & MEM_RANGE_GPU) ? " [gpu]" : "");
    return base;
}

// A GPU-visible range: a section viewed by the title where it asked, and by us elsewhere. Pages are
// committed through the title's view, now or (lazy) as they are touched.
static void* alloc_section_range(u64 size, bool commit, bool lazy, u32 protect,
                                 const MemAddressLimits& limits, u32 range_flags, u64 xflags) {
    size = ALIGN_UP(size, MEM_PAGE_SIZE);
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_RESERVE,
                                        (DWORD)(size >> 32), (DWORD)size, nullptr);
    if (!section) {
        LOG_E("memory", "cannot create a %llu MiB section for GPU memory (%lu)", size >> 20, GetLastError());
        return nullptr;
    }
    MEM_ADDRESS_REQUIREMENTS req;
    fill_address_requirements(limits, &req);
    MEM_EXTENDED_PARAMETER param = {};
    param.Type = MemExtendedParameterAddressRequirements;
    param.Pointer = &req;
    // Caching follows the section: plain write-back, which the GPU snoops.
    u32 page_protect =
        (protect & 0xFF) == PAGE_NOACCESS || !(protect & 0xFF) ? PAGE_READWRITE : protect & 0xFF;
    // Views take only some placement requirements; a placeholder takes them all and the view replaces it.
    u8* placeholder = (u8*)g_mem.virtual_alloc2(
        GetCurrentProcess(), nullptr, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, &param, 1);
    u8* title = placeholder ? (u8*)g_mem.map_view3(section, GetCurrentProcess(), placeholder, 0, size,
                                                   MEM_REPLACE_PLACEHOLDER, page_protect, nullptr, 0)
                            : nullptr;
    if (placeholder && !title)
        VirtualFree(placeholder, 0, MEM_RELEASE);
    u8* host = title ? (u8*)g_mem.map_view3(section, GetCurrentProcess(), nullptr, 0, size, 0, PAGE_READWRITE,
                                            nullptr, 0)
                     : nullptr;
    if (!host) {
        LOG_E("memory", "cannot map a %llu MiB GPU memory section (%lu)", size >> 20, GetLastError());
        if (title)
            g_mem.unmap_view2(GetCurrentProcess(), title, 0);
        CloseHandle(section);
        return nullptr;
    }
    if (commit && !lazy && !VirtualAlloc(title, size, MEM_COMMIT, page_protect)) {
        LOG_E("memory", "cannot commit %llu MiB of GPU memory (%lu)", size >> 20, GetLastError());
        g_mem.unmap_view2(GetCurrentProcess(), host, 0);
        g_mem.unmap_view2(GetCurrentProcess(), title, 0);
        CloseHandle(section);
        return nullptr;
    }
    add_range(title, size, range_flags | MEM_RANGE_SECTION | (lazy ? MEM_RANGE_LAZY : 0), page_protect,
              xflags, nullptr, nullptr, section, host, commit && !lazy);
    return title;
}

void* mem_alloc_virtual(void* base, u64 size, u32 alloc_type, u32 protect, const MemAddressLimits& limits,
                        u32 range_flags, u64 xflags) {
    void* p;
    if (!base && (range_flags & MEM_RANGE_GPU) && (alloc_type & (MEM_RESERVE | MEM_COMMIT))) {
        bool commit = (alloc_type & MEM_COMMIT) != 0;
        return alloc_section_range(size, commit, commit && size >= LAZY_COMMIT_MIN, protect, limits,
                                   range_flags, xflags);
    }
    // A title's big commits are pools it fills over time: reserve them, commit as they're touched.
    bool lazy = !base && (alloc_type & MEM_COMMIT) && size >= LAZY_COMMIT_MIN;
    if (lazy) {
        // Reserve the whole range tracked below: granules commit up to its end.
        size = ALIGN_UP(size, MEM_PAGE_SIZE);
        alloc_type = (alloc_type & ~MEM_COMMIT) | MEM_RESERVE;
        range_flags |= MEM_RANGE_LAZY;
    }
    if (base) {
        // Committing inside an existing reservation (or a fixed-address request): no constraints.
        // Section views commit with the protection they were mapped with (caching is the section's).
        MemRange r;
        if (mem_query_range(base, &r) && (r.flags & MEM_RANGE_SECTION))
            protect = r.protect;
        // Committing pages already committed resets their protection: tracking protects them again,
        // under the range lock so that no access sees them in between.
        AcquireSRWLockExclusive(&g_mem.range_lock);
        tracking_ranges_changed();
        p = VirtualAlloc(base, size, alloc_type, protect);
        RangeSlot* s = p && (alloc_type & MEM_COMMIT) ? find_range_locked(base) : nullptr;
        if (s && !(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            u64 lo = ALIGN_DOWN((u64)base, (u64)HOST_PAGE), hi = ALIGN_UP((u64)base + size, (u64)HOST_PAGE);
            u64 end = (u64)s->info.base + s->info.size;
            u64 clamped_hi = hi < end ? hi : end;
            range_mark_committed(s, lo, clamped_hi);
            tracking_committed(s, lo, clamped_hi);
            u64 ev_lo = lo < (u64)s->info.base ? (u64)s->info.base : lo;
            if (clamped_hi > ev_lo) {
                mem_va_append(s->va_generation, ev_lo, clamped_hi - ev_lo,
                              mem_va_category_from_flags(s->info.flags), MEM_VA_COMMIT, s->info.flags);
                if (s->host) // committing the section commits it through the host view as well
                    mem_va_append(s->va_host_generation, (u64)s->host + (ev_lo - (u64)s->info.base),
                                  clamped_hi - ev_lo, MEM_VA_CAT_SECTION, MEM_VA_COMMIT, s->info.flags);
            }
        }
        ReleaseSRWLockExclusive(&g_mem.range_lock);
    } else {
        MEM_ADDRESS_REQUIREMENTS req;
        fill_address_requirements(limits, &req);
        MEM_EXTENDED_PARAMETER param = {};
        param.Type = MemExtendedParameterAddressRequirements;
        param.Pointer = &req;
        p = g_mem.virtual_alloc2(GetCurrentProcess(), nullptr, size, alloc_type, protect, &param, 1);
    }
    if (!p)
        return nullptr;
    // Fresh reservations are tracked; commits into an existing tracked range are not new ranges.
    if (!base || !mem_is_tracked(base)) {
        if (range_flags & (MEM_RANGE_GPU | MEM_RANGE_LAZY)) {
            u64 aligned_size = ALIGN_UP(size, MEM_PAGE_SIZE);
            bool committed_now = (alloc_type & MEM_COMMIT) != 0 && !lazy;
            bool all_comm = committed_now && aligned_size == ALIGN_UP(size, (u64)HOST_PAGE);
            u64 init_comm = committed_now && !all_comm ? ALIGN_UP(size, (u64)HOST_PAGE) : 0;
            add_range((u8*)p, aligned_size, range_flags, protect, xflags, nullptr, nullptr, nullptr, nullptr,
                      all_comm, init_comm);
        }
    }
    return p;
}

static bool frame_allocated(u64 pfn) {
    AcquireSRWLockShared(&g_mem.phys_lock);
    bool ok = frame_of_locked(pfn) != MEM_INVALID_PFN;
    ReleaseSRWLockShared(&g_mem.phys_lock);
    return ok;
}

// Where a frame mapped at `page` of a placeholder range should live in real memory. Each slice of
// REGION_PAGES pages of the range claims a free region when it first needs one and lays its pages
// out in it in address order, so pages the title maps next to each other are next to each other in
// memory, whatever order it maps them in. That is what lets the GPU see a range of title memory as
// one block (see MemBlock); slices touched in order usually get neighbouring regions, which extends
// blocks across them. Without a region to claim, a page follows its predecessor. Range lock and
// phys_lock held.
static u32 preferred_real(RangeSlot* s, u32 page, u32 previous) {
    // Only memory the GPU reads in place needs this: a window over title memory is one block of real
    // memory (GPU-visible memory the CPU can access; the page tables serve the rest, and CPU-only
    // views don't need it). Other frames fill holes in the chunks there are (find_free_real).
    if ((s->info.flags & (MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS)) != (MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS))
        return MEM_INVALID_PFN;
    u32 slice = page / REGION_PAGES;
    if (s->anchors[slice] == MEM_INVALID_PFN)
        s->anchors[slice] = claim_free_region();
    if (s->anchors[slice] != MEM_INVALID_PFN)
        return s->anchors[slice] + page % REGION_PAGES;
    if (previous == MEM_INVALID_PFN && page > 0) {
        const MemRegion& r = s->regions[region_find(s, page - 1)];
        if (r.pfn != REGION_PLACEHOLDER)
            previous = r.pfn + (page - 1 - r.first_page);
    }
    return previous == MEM_INVALID_PFN ? MEM_INVALID_PFN : previous + 1;
}

// Gives up the range's claims on regions. Range lock held.
static void release_anchors(RangeSlot* s) {
    u32 slices = (range_pages(s) + REGION_PAGES - 1) / REGION_PAGES;
    AcquireSRWLockExclusive(&g_mem.phys_lock);
    for (u32 i = 0; i < slices; i++) {
        if (s->anchors[i] != MEM_INVALID_PFN)
            g_mem.region_claimed[s->anchors[i] / REGION_PAGES] = false;
    }
    ReleaseSRWLockExclusive(&g_mem.phys_lock);
    free(s->anchors);
    s->anchors = nullptr;
}

// Backs the frames `ids` (MEM_INVALID_PFN: none) at pages [first, first + count) and maps them, one
// view per run of consecutive real frames within a chunk. Range lock held exclusively.
static void back_and_map_locked(RangeSlot* s, u32 first, u32 count, const u32* ids) {
    u32* reals = (u32*)malloc(count * sizeof(u32));
    if (!reals)
        FATAL("out of memory mapping %u pages", count);
    AcquireSRWLockExclusive(&g_mem.phys_lock);
    for (u32 i = 0; i < count; i++) {
        u32 previous = i > 0 ? reals[i - 1] : MEM_INVALID_PFN;
        reals[i] = ids[i] == MEM_INVALID_PFN ? MEM_INVALID_PFN
                                             : bind_frame(ids[i], preferred_real(s, first + i, previous));
    }
    ReleaseSRWLockExclusive(&g_mem.phys_lock);
    for (u32 i = 0; i < count;) {
        u32 real = reals[i];
        u32 run = 1;
        if (real == MEM_INVALID_PFN) {
            while (i + run < count && reals[i + run] == MEM_INVALID_PFN)
                run++;
            unmap_run(s, first + i, run);
            mem_va_append(s->va_generation, (u64)page_va(s, first + i), (u64)run * MEM_PAGE_SIZE,
                          mem_va_category_from_flags(s->info.flags), MEM_VA_UNMAP, s->info.flags);
        } else {
            while (i + run < count && reals[i + run] == real + run && (real + run) % MEM_CHUNK_PAGES != 0)
                run++;
            map_run(s, first + i, run, real);
            mem_va_append(s->va_generation, (u64)page_va(s, first + i), (u64)run * MEM_PAGE_SIZE,
                          mem_va_category_from_flags(s->info.flags), MEM_VA_BACKED, s->info.flags);
        }
        i += run;
    }
    free(reals);
}

// --- Lazy backing ------------------------------------------------------------------------------------
//
// Titles map far more frames than they touch (whole pools at once), and every backed frame costs
// commit charge. So a mapped frame stays pending, its page a placeholder, until the page is first
// touched: by the CPU (an access fault, see on_access_fault) or by us for the GPU and for kernel I/O
// (mem_prepare). Then the pending frames of the page's whole slice are backed together, which keeps
// the slice's frames consecutive in one region for the GPU and makes later touches nearby free.

// Backs the pending frames of the slice holding `page`. Range lock held exclusively.
static void back_slice_locked(RangeSlot* s, u32 page) {
    u32 lo = page - page % REGION_PAGES;
    u32 hi = lo + REGION_PAGES < range_pages(s) ? lo + REGION_PAGES : range_pages(s);
    for (u32 p = lo; p < hi;) {
        if (s->pending[p] == MEM_INVALID_PFN) {
            p++;
            continue;
        }
        u32 run = 1;
        while (p + run < hi && s->pending[p + run] != MEM_INVALID_PFN)
            run++;
        back_and_map_locked(s, p, run, &s->pending[p]);
        memset(&s->pending[p], 0xFF, run * sizeof(u32));
        p += run;
    }
}

// Backs the pending frames under [addr, addr + size) of a placeholder range. Range lock held
// exclusively. Returns whether anything was pending.
static bool back_range_locked(RangeSlot* s, const u8* addr, u64 size) {
    if (!s->pending)
        return false;
    u32 first = (u32)((u64)(addr - s->info.base) >> MEM_PAGE_SHIFT);
    u64 end = ((u64)(addr - s->info.base) + size + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
    u32 last = (u32)(end < range_pages(s) ? end : range_pages(s));
    bool any = false;
    for (u32 p = first; p < last; p++) {
        if (s->pending[p] != MEM_INVALID_PFN) {
            back_slice_locked(s, p);
            any = true;
        }
    }
    return any;
}

// Commits the granules of a lazily committed range under [addr, addr + size). Commits already
// there stay. Range lock held exclusively.
static bool commit_lazy_locked(RangeSlot* s, const u8* addr, u64 size) {
    const u8* range_end = s->info.base + s->info.size;
    u8* lo = (u8*)ALIGN_DOWN((uptr)addr, LAZY_COMMIT_GRANULE);
    u8* hi = (u8*)ALIGN_UP((uptr)(addr + size), LAZY_COMMIT_GRANULE);
    lo = lo > s->info.base ? lo : s->info.base;
    hi = hi < range_end ? hi : (u8*)range_end;
    u64 first_hp = (u64)(lo - s->info.base) / HOST_PAGE;
    u64 last_hp = (u64)(hi - s->info.base) / HOST_PAGE;
    if (range_all_pages_committed(s, first_hp, last_hp))
        return true;
    if (VirtualAlloc(lo, (u64)(hi - lo), MEM_COMMIT, mapping_protect(s))) {
        range_mark_committed(s, (u64)lo, (u64)hi);
        tracking_committed(s, (u64)lo, (u64)hi); // committing pages already there resets their protection
        // Reached from the VEH for a faulted granule: a fixed-array append under the range lock the
        // handler already holds, so the fault path stays allocation/lock/I/O-free (see mem_va_append).
        mem_va_append(s->va_generation, (u64)lo, (u64)(hi - lo), mem_va_category_from_flags(s->info.flags),
                      MEM_VA_COMMIT, s->info.flags);
        if (s->host) // a lazy section granule committed via the title view shows in the host view too
            mem_va_append(s->va_host_generation, (u64)s->host + ((u64)lo - (u64)s->info.base),
                          (u64)(hi - lo), MEM_VA_CAT_SECTION, MEM_VA_COMMIT, s->info.flags);
        return true;
    }
    LOG_E("memory", "cannot commit title memory %p+0x%llx (%lu)", lo, (u64)(hi - lo), GetLastError());
    return false;
}

void mem_prepare(const void* addr, u64 size) {
    const u8* p = (const u8*)addr;
    const u8* end = p + size;
    // Fast path: check under shared lock whether any pending or uncommitted lazy pages exist in [addr, addr + size).
    bool need_work = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    for (const u8* scan = p; scan < end && !need_work;) {
        const RangeSlot* s = find_range_locked(scan);
        if (!s)
            break;
        const u8* range_end = s->info.base + s->info.size;
        const u8* stop = end < range_end ? end : range_end;
        if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
            if (s->pending) {
                u32 first = (u32)((u64)(scan - s->info.base) >> MEM_PAGE_SHIFT);
                u64 last_u64 = ((u64)(stop - s->info.base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
                u32 last = (u32)(last_u64 < range_pages(s) ? last_u64 : range_pages(s));
                for (u32 pg = first; pg < last; pg++) {
                    if (s->pending[pg] != MEM_INVALID_PFN) {
                        need_work = true;
                        break;
                    }
                }
            }
        } else if (s->info.flags & MEM_RANGE_LAZY) {
            u64 first_hp = (u64)(scan - s->info.base) / HOST_PAGE;
            u64 last_hp = ((u64)(stop - s->info.base) + HOST_PAGE - 1) / HOST_PAGE;
            if (!range_all_pages_committed(s, first_hp, last_hp))
                need_work = true;
        }
        scan = stop;
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!need_work)
        return;

    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    while (p < end) {
        RangeSlot* s = find_range_locked(p);
        if (!s)
            break;
        const u8* range_end = s->info.base + s->info.size;
        u64 n = (u64)((end < range_end ? end : range_end) - p);
        if (s->info.flags & MEM_RANGE_PLACEHOLDER)
            back_range_locked(s, p, n);
        else if (s->info.flags & MEM_RANGE_LAZY)
            commit_lazy_locked(s, p, n);
        p = range_end;
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
}

// Whether the page holding `addr` now allows the faulting access (0 read, 1 write, 8 execute).
bool access_allowed(const void* addr, ULONG_PTR access) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(addr, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_GUARD))
        return false;
    const u32 writable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    const u32 readable = writable | PAGE_READONLY | PAGE_EXECUTE_READ;
    const u32 executable = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    u32 p = mbi.Protect & 0xFF;
    return access == 1 ? (p & writable) != 0 : access == 8 ? (p & executable) != 0 : (p & readable) != 0;
}

// Retries in a row of one address that tracking protects against but doesn't claim, per thread: an
// access retried again and again is one nobody claims (a fault that would otherwise loop forever).
#define MAX_RETRIES 64

static volatile long g_retry_seen = 0;

static inline void clear_retry_state() {
    if (g_retry_seen && g_retry_address.get())
        g_retry_address.set(0);
}

static bool retry_allowed(u64 addr) {
    if (!g_retry_seen)
        g_retry_seen = 1;
    if (g_retry_address.get() != addr) {
        g_retry_address.set(addr);
        g_retry_count.set(0);
    }
    u64 n = g_retry_count.get() + 1;
    g_retry_count.set(n);
    if (n <= MAX_RETRIES)
        return true;
    LOG_E("memory", "an access to %p keeps faulting and nothing claims it", (void*)addr);
    return false;
}

// CPU access to title memory we haven't backed yet: back it and retry the access. Remapping a
// placeholder range can also leave a page briefly unmapped (a view is split by unmapping it and
// mapping its pieces again) while other threads use it; holding the range lock waits that out, and
// the access is retried if the page is there now.
static LONG access_fault(EXCEPTION_POINTERS* ep) {
    const EXCEPTION_RECORD* e = ep->ExceptionRecord;
    if (e->ExceptionCode == EXCEPTION_SINGLE_STEP)
        return tracking_single_step(ep) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
    if (e->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->NumberParameters < 2)
        return EXCEPTION_CONTINUE_SEARCH;
    const u8* addr = (const u8*)e->ExceptionInformation[1];
    ULONG_PTR access = e->ExceptionInformation[0];
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u32 track_flags = 0;
    if (access == 1) {
        bool was_taken = false;
        if (tracking_write_fault(ep, (u64)addr, &was_taken, &track_flags)) {
            u32 eff_cat = mem_audit_flags_are_chunk(track_flags) ? MEM_AUDIT_CHUNK : mem_audit_classify(addr);
            mem_audit_note(eff_cat, MEM_AUDIT_TRACKED, true);
            clear_retry_state(); // claimed: retries start over
            if (t0)
                prof_add_batch(was_taken ? PROF_VEH_ACCESS_FAULT : PROF_VEH_WRITE_FAULT, 1,
                               prof_qpc_to_us(prof_now_qpc() - t0));
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    } else if (tracking_access_fault((u64)addr, &track_flags)) {
        u32 eff_cat = mem_audit_flags_are_chunk(track_flags) ? MEM_AUDIT_CHUNK : mem_audit_classify(addr);
        mem_audit_note(eff_cat, MEM_AUDIT_TRACKED, true);
        clear_retry_state(); // claimed: retries start over
        if (t0)
            prof_add_batch(PROF_VEH_ACCESS_FAULT, 1, prof_qpc_to_us(prof_now_qpc() - t0));
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // Fast reject untracked faults under shared lock so they never contend on range_lock exclusive.
    AcquireSRWLockShared(&g_mem.range_lock);
    bool in_range = find_range_locked(addr) != nullptr;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!in_range) {
        mem_audit_note(mem_audit_classify(addr), MEM_AUDIT_UNCLAIMED, false);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    RangeSlot* s = find_range_locked(addr);
    bool backed = false;
    if (s && (s->info.flags & MEM_RANGE_PLACEHOLDER)) {
        backed = back_range_locked(s, addr, 1);
    } else if (s && (s->info.flags & MEM_RANGE_LAZY)) {
        // Only uncommitted lazy pages are ours to commit.
        u64 hp = (u64)(addr - s->info.base) / HOST_PAGE;
        backed = !range_page_committed(s, hp) && commit_lazy_locked(s, addr, 1);
    }
    // Other threads may have changed the page since this one faulted (backed or committed it, protected
    // it for tracking, released it). With the range lock held exclusively its protection is settled: an
    // access it allows now is retried, and so is one tracking protects against (claimed when it faults
    // again). A few retries in a row on one address mean nobody claims it.
    bool allowed = !backed && s && access_allowed(addr, access);
    bool tracked = !backed && !allowed && s && tracking_protects_access(s, (u64)addr, access == 1);
    u32 ex_flags = s ? s->info.flags : 0;
    u32 audit_outcome = MEM_AUDIT_UNCLAIMED;
    if (backed && s && (s->info.flags & MEM_RANGE_LAZY) && !(s->info.flags & MEM_RANGE_PLACEHOLDER))
        audit_outcome = MEM_AUDIT_LAZY_COMMIT;
    else if (backed)
        audit_outcome = MEM_AUDIT_PENDING_BACK;
    else if (allowed)
        audit_outcome = MEM_AUDIT_ALLOWED_RETRY;
    else if (tracked)
        audit_outcome = MEM_AUDIT_TRACKED;
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    u32 audit_eff_cat = mem_audit_flags_are_chunk(ex_flags) ? MEM_AUDIT_CHUNK : mem_audit_classify(addr);
    // A retry the page allows can't fault again by itself; one tracking protects against faults again
    // and is claimed then, unless tracking keeps declining it: only those count.
    bool retry = backed || allowed || (tracked && retry_allowed((u64)addr));
    mem_audit_note(audit_eff_cat, audit_outcome, retry);
    if (backed || allowed)
        clear_retry_state();
    if (!retry && s && access == 1)
        tracking_describe_write_fault((u64)addr);
    if (t0 && retry)
        prof_add_batch(PROF_VEH_ACCESS_FAULT, 1, prof_qpc_to_us(prof_now_qpc() - t0));
    return retry ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

// The faulting thread's last error is the title's: whatever handling the fault takes, it stays.
static LONG CALLBACK on_access_fault(EXCEPTION_POINTERS* ep) {
    DWORD error = GetLastError();
    LONG result;
    {
        ParkingDelay delay;
        result = access_fault(ep);
    }
    SetLastError(error);
    return result;
}

// The frame a page mapping entry names, or MEM_INVALID_PFN. Titles release slots by mapping page
// number 0 over them (console page numbers start above it), so 0 unmaps like a missing array.
static u32 entry_frame(const u64* pfns, u64 i) {
    bool frame = pfns && pfns[i] != MEM_INVALID_PFN && pfns[i] != 0;
    return frame ? (u32)(pfns[i] >> MEM_PAGE_NUMBER_SHIFT) : MEM_INVALID_PFN;
}

// Maps (or unmaps, for MEM_INVALID_PFN entries or pfns == nullptr) `count` consecutive pages at
// `va`. Frames are backed when first touched (see "Lazy backing"). Pages that keep their frame are
// left as they are: titles map the same frames again often (whole pools every frame), and that is
// no change. [*changed_first, + *changed_count) gets the pages that did change (count 0: none).
// Range lock held exclusively.
static bool map_span_locked(void* va, u64 count, const u64* pfns, u64* changed_first, u64* changed_count) {
    *changed_first = 0;
    *changed_count = 0;
    RangeSlot* s = find_range_locked(va);
    if (!s || !(s->info.flags & MEM_RANGE_PLACEHOLDER) || ((uptr)va & (MEM_PAGE_SIZE - 1))) {
        LOG_E("memory", "physical map target %p is not a page in a placeholder range", va);
        return false;
    }
    u32 first = (u32)((u64)((u8*)va - s->info.base) >> MEM_PAGE_SHIFT);
    if (count > range_pages(s) - first) {
        LOG_E("memory", "physical map of %llu pages at %p runs past its range", count, va);
        return false;
    }
    // Validate everything before changing anything.
    for (u64 i = 0; pfns && i < count; i++) {
        if (pfns[i] != MEM_INVALID_PFN && pfns[i] != 0 && !frame_allocated(pfns[i])) {
            LOG_E("memory", "page 0x%llx mapped at %p is not an allocated page frame", pfns[i],
                  (u8*)va + (i << MEM_PAGE_SHIFT));
            return false;
        }
    }
    // The pages whose frame changes: [lo, hi) of the span.
    u64 lo = count, hi = 0;
    AcquireSRWLockShared(&g_mem.phys_lock);
    for (u64 i = 0; i < count; i++) {
        if (frame_at_locked(s, first + (u32)i) != entry_frame(pfns, i)) {
            lo = lo < i ? lo : i;
            hi = i + 1;
        }
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    if (lo >= hi)
        return true;
    first += (u32)lo;
    pfns = pfns ? pfns + lo : nullptr;
    count = hi - lo;
    *changed_first = lo;
    *changed_count = count;

    if (pfns && !s->pending) {
        s->pending = (u32*)malloc((u64)range_pages(s) * sizeof(u32));
        if (!s->pending)
            FATAL("out of memory tracking mappings");
        memset(s->pending, 0xFF, (u64)range_pages(s) * sizeof(u32));
    }
    // Whatever was mapped there goes; the new frames wait for their first touch.
    AcquireSRWLockShared(&g_mem.phys_lock);
    for (u64 i = 0; i < count; i++) {
        u32 old = frame_at_locked(s, first + (u32)i);
        if (old != MEM_INVALID_PFN)
            note_unmapped(old, (u64)page_va(s, first + (u32)i));
    }
    ReleaseSRWLockShared(&g_mem.phys_lock);
    unmap_run(s, first, (u32)count);
    for (u64 i = 0; s->pending && i < count; i++) {
        s->pending[first + i] = entry_frame(pfns, i);
        if (s->pending[first + i] != MEM_INVALID_PFN)
            note_mapped(s->pending[first + i], (u64)page_va(s, first + (u32)i));
    }
    // One MAP/UNMAP event per run of mapped/unmapped pages in the changed span (pfns is the trimmed
    // span, null when unmapping): pending until touched, BACKED events mark the materialization.
    for (u64 i = 0; i < count;) {
        bool mapped = entry_frame(pfns, i) != MEM_INVALID_PFN;
        u64 run = 1;
        while (i + run < count && (entry_frame(pfns, i + run) != MEM_INVALID_PFN) == mapped)
            run++;
        mem_va_append(s->va_generation, (u64)page_va(s, first + (u32)i), run * MEM_PAGE_SIZE,
                      mem_va_category_from_flags(s->info.flags), mapped ? MEM_VA_MAP : MEM_VA_UNMAP,
                      s->info.flags);
        i += run;
    }
    return true;
}

bool mem_map_physical(void* va, u64 count, const u64* pfns) {
    u64 first, changed;
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    bool ok = map_span_locked(va, count, pfns, &first, &changed);
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    if (ok && changed)
        notify_mapping_changed((const u8*)va + (first << MEM_PAGE_SHIFT), changed << MEM_PAGE_SHIFT);
    return ok;
}

bool mem_map_physical_scatter(void* const* vas, u64 count, const u64* pfns) {
    // Entries at consecutive addresses form spans, which map_span_locked turns into runs. The changed
    // part of each span is noted for the listeners, called once the range lock is released.
    MemChange local[64];
    MemChange* changes = local;
    u32 change_count = 0, change_capacity = ARRAY_COUNT(local);
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    bool ok = true;
    for (u64 i = 0; ok && i < count;) {
        u64 span = 1;
        while (i + span < count && (u8*)vas[i + span] == (u8*)vas[i] + (span << MEM_PAGE_SHIFT))
            span++;
        u64 first, changed;
        ok = map_span_locked(vas[i], span, pfns ? pfns + i : nullptr, &first, &changed);
        if (ok && changed) {
            if (change_count == change_capacity) {
                change_capacity *= 2;
                MemChange* grown = (MemChange*)malloc(change_capacity * sizeof(MemChange));
                if (!grown)
                    FATAL("out of memory mapping pages");
                memcpy(grown, changes, change_count * sizeof(MemChange));
                if (changes != local)
                    free(changes);
                changes = grown;
            }
            changes[change_count++] = {(const u8*)vas[i] + (first << MEM_PAGE_SHIFT),
                                       changed << MEM_PAGE_SHIFT};
        }
        i += span;
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    // Spans before a failed one did change.
    notify_mappings_changed(changes, change_count);
    if (changes != local)
        free(changes);
    return ok;
}

bool mem_map_shifted(void* va, const void* source, u64 size) {
    mem_prepare(source, size);
    u8* base = (u8*)g_mem.virtual_alloc2(GetCurrentProcess(), va, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                                         PAGE_NOACCESS, nullptr, 0);
    if (base != va)
        return false;
    s64 shift = (const u8*)source - base;
    AcquireSRWLockExclusive(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked(source);
    u64 start = (u64)((const u8*)source - s->info.base);
    for (u64 done = 0; done < size;) {
        u32 r = region_find(s, (u32)((start + done) >> MEM_PAGE_SHIFT));
        u64 left = ((u64)region_end(s, r) << MEM_PAGE_SHIFT) - (start + done);
        u64 run = left < size - done ? left : size - done;
        u32 real = s->regions[r].pfn;
        u64 offset = ((u64)(real % MEM_CHUNK_PAGES) << MEM_PAGE_SHIFT) + start + done -
                     ((u64)s->regions[r].first_page << MEM_PAGE_SHIFT);
        if (run < size - done)
            win_split(base + done, run);
        if (!g_mem.map_view3(g_mem.chunks[real / MEM_CHUNK_PAGES], GetCurrentProcess(), base + done, offset,
                             run, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0))
            FATAL("mapping a shifted view at %p failed (%lu)", base + done, GetLastError());
        done += run;
    }
    AcquireSRWLockShared(&g_mem.phys_lock);
    for (u64 at = ALIGN_UP(start, MEM_PAGE_SIZE); at + MEM_PAGE_SIZE <= start + size; at += MEM_PAGE_SIZE)
        note_mapped(frame_at_locked(s, (u32)(at >> MEM_PAGE_SHIFT)), (u64)s->info.base + at - shift);
    ReleaseSRWLockShared(&g_mem.phys_lock);
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    add_range(base, size, MEM_RANGE_CPU_ACCESS | MEM_RANGE_SHIFTED, PAGE_READWRITE, 0, nullptr, nullptr,
              nullptr, nullptr, true);
    AcquireSRWLockExclusive(&g_mem.range_lock);
    find_range_locked(base)->shift = shift;
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    return true;
}

void* mem_alloc_physical_backed(u64 size, const MemAddressLimits& limits, u32 range_flags, u32 protect,
                                u64 xflags) {
    size = ALIGN_UP(size, MEM_PAGE_SIZE);
    u64 pages = size >> MEM_PAGE_SHIFT;
    u64* pfns = (u64*)VirtualAlloc(nullptr, pages * sizeof(u64), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!pfns)
        return nullptr;
    if (!mem_physical_alloc(pages, pfns)) {
        VirtualFree(pfns, 0, MEM_RELEASE);
        return nullptr;
    }
    void* base = mem_reserve_placeholder(size, limits, range_flags | MEM_RANGE_OWNS_PAGES, protect, xflags);
    if (!base) {
        mem_physical_free(pages, pfns);
    } else if (!mem_map_physical(base, pages, pfns)) {
        // A failed map changes nothing, so none of the frames is mapped (owned) yet.
        mem_release(base);
        mem_physical_free(pages, pfns);
        base = nullptr;
    }
    VirtualFree(pfns, 0, MEM_RELEASE);
    return base;
}

bool mem_release(void* base) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    RangeSlot* s = find_range_locked(base);
    if (!s || s->info.base != base) {
        ReleaseSRWLockExclusive(&g_mem.range_lock);
        return false;
    }
    tracking_range_released(s);
    // Frames the range owned, told to the listener once no lock is held (listeners take their own locks,
    // then ours).
    u64* freed = nullptr;
    u64 freed_count = 0;
    if ((s->info.flags & MEM_RANGE_PLACEHOLDER) && (s->info.flags & MEM_RANGE_OWNS_PAGES)) {
        freed = (u64*)malloc((u64)range_pages(s) * sizeof(u64));
        if (!freed)
            FATAL("out of memory releasing title memory");
    }
    if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
        AcquireSRWLockShared(&g_mem.phys_lock);
        for (u32 p = 0; p < range_pages(s); p++) {
            u32 id = frame_at_locked(s, p);
            if (id != MEM_INVALID_PFN)
                note_unmapped(id, (u64)page_va(s, p));
        }
        ReleaseSRWLockShared(&g_mem.phys_lock);
        // Each region is one placeholder or one view, so each is released exactly once. Unmapping
        // a view without MEM_PRESERVE_PLACEHOLDER frees its address space as well.
        bool owns = (s->info.flags & MEM_RANGE_OWNS_PAGES) != 0;
        for (u32 i = 0; i < s->region_count; i++) {
            const MemRegion& r = s->regions[i];
            u8* va = page_va(s, r.first_page);
            bool ok;
            if (r.pfn == REGION_PLACEHOLDER) {
                ok = VirtualFree(va, 0, MEM_RELEASE) != FALSE;
            } else {
                ok = g_mem.unmap_view2(GetCurrentProcess(), va, 0) != FALSE;
                if (owns) {
                    for (u32 p = 0; p < region_end(s, i) - r.first_page; p++)
                        freed[freed_count++] = (u64)g_mem.real_to_id[r.pfn + p] << MEM_PAGE_NUMBER_SHIFT;
                }
            }
            if (!ok)
                LOG_E("memory", "releasing %p failed (%lu)", va, GetLastError());
        }
        // Frames that were never touched are owned too.
        for (u32 p = 0; owns && s->pending && p < range_pages(s); p++) {
            if (s->pending[p] != MEM_INVALID_PFN)
                freed[freed_count++] = (u64)s->pending[p] << MEM_PAGE_NUMBER_SHIFT;
        }
        free(s->pending);
        free(s->regions);
        release_anchors(s);
    }
    HANDLE section = (s->info.flags & MEM_RANGE_SECTION) ? s->section : nullptr;
    free(s->gpu_read_only);
    free(s->committed);
    u64 size = s->info.size;
    u64 va_generation = s->va_generation;
    u32 va_category = mem_va_category_from_flags(s->info.flags);
    u32 va_flags = s->info.flags;
    u8* va_host = (s->info.flags & MEM_RANGE_SECTION) ? s->host : nullptr;
    u64 va_host_generation = s->va_host_generation;
    u32 idx = (u32)(s - g_mem.ranges);
    if (idx + 1 < g_mem.range_count)
        memmove(&g_mem.ranges[idx], &g_mem.ranges[idx + 1], (g_mem.range_count - idx - 1) * sizeof(RangeSlot));
    g_mem.range_count--;
    // Only now has the range actually been removed: count the successful release here, never earlier
    // (the work above can LOG_E per-region failures but still removes the range; a FATAL there would
    // not have counted). Bytes are the removed range's reserved size, whatever its class was.
    InterlockedAdd64(&g_audit_release_bytes, (LONG64)size);
    InterlockedIncrement64(&g_audit_release_count);
    mem_va_append(va_generation, (u64)base, size, va_category, MEM_VA_RELEASE, va_flags);
    if (va_host && va_host_generation) // the host view's lifetime closes with the range's
        mem_va_append(va_host_generation, (u64)va_host, size, MEM_VA_CAT_SECTION, MEM_VA_RELEASE, va_flags);
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    notify_mapping_changed((const u8*)base, size);
    // Memory of the range's own goes only now: until the listeners let go of it, uploads read it.
    if (va_flags & MEM_RANGE_SECTION) {
        // GPU heaps over our view keep its pages until the GPU is done with them (the notification retired
        // the windows).
        if (!g_mem.unmap_view2(GetCurrentProcess(), base, 0) ||
            !g_mem.unmap_view2(GetCurrentProcess(), va_host, 0))
            LOG_E("memory", "releasing GPU memory %p failed (%lu)", base, GetLastError());
        CloseHandle(section);
    } else if (!(va_flags & MEM_RANGE_PLACEHOLDER)) {
        VirtualFree(base, 0, MEM_RELEASE);
    }
    // Nothing shows the owned frames any more; they're free for others once the listener let go of them.
    if (freed_count && g_frames_freed_listener)
        g_frames_freed_listener(freed_count, freed);
    if (freed_count)
        physical_free(freed_count, freed);
    free(freed);
    return true;
}

void mem_set_gpu_window(u64 lowest, u64 highest) {
    g_mem.gpu_lowest = lowest;
    g_mem.gpu_highest = highest;
}

void mem_gpu_window(u64* lowest, u64* highest) {
    *lowest = g_mem.gpu_lowest;
    *highest = g_mem.gpu_highest;
}

bool mem_decommit_virtual(void* base, u64 size) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    BOOL ok = VirtualFree(base, size, MEM_DECOMMIT);
    if (ok) {
        RangeSlot* ds = find_range_locked(base);
        u64 dbytes = size ? ALIGN_UP(size, (u64)HOST_PAGE) : (ds ? ds->info.size : 0);
        InterlockedAdd64(&g_audit_decommit_bytes, (LONG64)dbytes);
        InterlockedIncrement64(&g_audit_decommit_count);
        RangeSlot* s = find_range_locked(base);
        if (s && !(s->info.flags & (MEM_RANGE_PLACEHOLDER | MEM_RANGE_SECTION))) {
            u64 lo = ALIGN_DOWN((u64)base, (u64)HOST_PAGE);
            u64 hi = size ? ALIGN_UP((u64)base + size, (u64)HOST_PAGE) : (u64)s->info.base + s->info.size;
            range_mark_decommitted(s, lo, hi);
            u64 range_lo = (u64)s->info.base, range_hi = range_lo + s->info.size;
            u64 ev_lo = lo < range_lo ? range_lo : lo, ev_hi = hi < range_hi ? hi : range_hi;
            if (ev_hi > ev_lo)
                mem_va_append(s->va_generation, ev_lo, ev_hi - ev_lo,
                              mem_va_category_from_flags(s->info.flags), MEM_VA_DECOMMIT, s->info.flags);
        }
    }
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    return ok != FALSE;
}

void mem_note_custom_protect(const void* addr) {
    AcquireSRWLockExclusive(&g_mem.range_lock);
    tracking_ranges_changed();
    RangeSlot* s = find_range_locked(addr);
    if (s && !(s->info.flags & MEM_RANGE_PLACEHOLDER))
        s->custom_protect = true;
    ReleaseSRWLockExclusive(&g_mem.range_lock);
}
