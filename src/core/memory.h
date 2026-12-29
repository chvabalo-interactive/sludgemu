#pragma once

#include "common/types.h"

// Console-style memory model on top of Win32.
//
// "Physical" memory is divided into 64 KiB page frames, backed by committed pagefile sections
// ("chunks") created as frames are allocated. Titles reserve placeholder ranges and map page
// frames into them themselves, so the same physical page can be visible at several virtual
// addresses, exactly as on console. Every chunk is also mapped once into a linear view, which
// gives us (and the GPU layer) a stable view of every page frame.
//
// Mappings are 64 KiB granular because console pages are (and Windows view granularity matches),
// but runs of consecutive frames are mapped as one view.
//
// Every range the title marks as GPU-visible is tracked, so the graphics layer can find the host
// memory behind title GPU addresses (mem_backing_block) and hear about mapping changes.

#define MEM_PAGE_SIZE  KiB(64)
#define MEM_PAGE_SHIFT 16

// Physical memory is committed in chunks of this size (each one a section; see memory.cpp).
#define MEM_CHUNK_SIZE  MiB(256)
#define MEM_CHUNK_PAGES (MEM_CHUNK_SIZE / MEM_PAGE_SIZE)
#define MEM_INVALID_PFN 0xFFFFFFFFu

// Page numbers exchanged with titles count 4 KiB units, like console page numbers: a page frame's
// number is its index shifted left by this, so it is a multiple of 16 and the next frame's number
// is 16 higher. Titles depend on that (some store page numbers without their low four bits).
#define MEM_PAGE_NUMBER_SHIFT 4

enum MemRangeFlags : u32 {
    MEM_RANGE_GPU = 1u << 0,         // GPU visible
    MEM_RANGE_PLACEHOLDER = 1u << 1, // reserved for physical page mapping
    MEM_RANGE_CPU_ACCESS = 1u << 2,  // CPU may access (not GPU-only)
    MEM_RANGE_OWNS_PAGES = 1u << 3,  // physical pages were allocated with the range; freed on release
    MEM_RANGE_LAZY = 1u << 4,        // committed by the title but reserved here, committed when touched
    MEM_RANGE_SECTION = 1u << 5, // a section the GPU sees through a view of its own (see mem_alloc_virtual)
    // Graphics memory the CPU writes but never reads back (on the console: write-combined, GPU
    // noncoherent, GPU-cached). Its GPU copy lives in video memory (see gpu/page_tables.cpp).
    MEM_RANGE_GPU_LOCAL = 1u << 6,
    // Some pages of the range are GPU read-only (see mem_set_gpu_protection); never cleared once set.
    MEM_RANGE_GPU_READ_ONLY = 1u << 7,
    MEM_RANGE_SHIFTED = 1u << 8, // shows frames of a placeholder range (see mem_map_shifted)
};

// Lazily-committed ranges commit one granule at a time when touched (the GPU window granule over them
// matches it, gpu/gpu_window.cpp).
#define LAZY_COMMIT_GRANULE MiB(1)

// Description of a tracked range. Ranges can be released by another thread at any time, so they
// are only ever handed out by copy.
struct MemRange {
    u8* base;
    u64 size;
    u32 flags;   // MemRangeFlags
    u32 protect; // host page protection used for mappings
    u64 xflags;  // console allocation flags as passed by the title (for logging / later use)
};

bool mem_init(u64 physical_bytes);

// Whether the system can commit `bytes` more right now. Commit (RAM and pagefile) is shared with every
// process, and Windows charges video memory allocations to it too.
bool mem_commit_available(u64 bytes);

// Physical page frames ------------------------------------------------------------------------

u64 mem_physical_total_pages();
u64 mem_physical_used_pages();

// Allocates `count` page frames (not necessarily contiguous) and stores their page numbers in
// `pfns`. Pages are committed and zeroed. Returns false (allocating nothing) if not enough are free.
bool mem_physical_alloc(u64 count, u64* pfns);
void mem_physical_free(u64 count, const u64* pfns);

// Physical lifetime generation of page frame `pfn`: incremented by every allocation of the frame ID, so
// a freed ID handed out again reads a new value; 0 if `pfn` names no allocated frame (the field keeps
// its last value while the ID is free, the accessor hides it). Uniqueness is of the pair (pfn,
// generation) - one generation value alone does not name one frame. It changes with the ID's allocation
// lifetime only - not when the frame is bound to system memory, nor when it is mapped at another
// address - so a shadow that stored (pfn, generation) never validates against a later allocation of the
// same ID. The table is 4 bytes per physical page.
u32 mem_physical_generation(u64 pfn);

// Host pointer to the page frame with page number `pfn`, through the linear view; nullptr if it
// isn't an allocated frame.
u8* mem_physical_ptr(u64 pfn);

// Whether page frame `pfn` has system memory yet: frames are bound when first touched, and read as
// zero until then (see mem_physical_alloc).
bool mem_physical_bound(u64 pfn);

// Bumped whenever a frame gains system memory (mem_physical_bound turns true): readers that serve an
// unbound frame's contents as zeros check this instead of scanning the bound bitmap.
u64 mem_physical_bind_generation();

// Host pointer to `pfn` if it is already bound to system memory, else nullptr (never binds).
u8* mem_physical_bound_ptr(u64 pfn);

// Called after frames are freed (no locks held), with their page numbers.
typedef void (*MemFramesFreedListener)(u64 count, const u64* pfns);
void mem_set_frames_freed_listener(MemFramesFreedListener listener);

// Called when a chunk of physical memory was made (see below), with its place in the linear view, before
// any of its frames is given out. The physical memory lock is held: the listener can't use frames.
typedef void (*MemChunkListener)(u32 chunk, void* view);
void mem_set_chunk_listener(MemChunkListener listener);

// Physical memory chunks (committed sections, nullptr until first used). Chunk i holds frames
// [i * MEM_CHUNK_PAGES, (i + 1) * MEM_CHUNK_PAGES). Allocations that fit in a chunk get consecutive
// frames of one chunk where possible, so the GPU can see them as one block.
u32 mem_physical_chunk_count();
u32 mem_physical_chunks_created(); // each commits MEM_CHUNK_SIZE of system memory
// Pages of physical memory bound to system memory (frames read or written so far, see bind_frame); with
// `va`, only those mapped in [va, va + size) of one placeholder range. Memory reports.
u64 mem_physical_bound_pages();
u64 mem_physical_bound_pages_at(const void* va, u64 size);
void* mem_physical_chunk(u32 index); // section HANDLE

// Where a host pointer into the linear view lies: its chunk and the offset in it. False for any
// other memory.
bool mem_linear_location(const void* host, u32* chunk, u64* offset);

// Fault audit (diagnostics): access faults the VEH claims or rejects are classified by address
// consumer without allocating, locking (beyond a try-lock) or logging in the handler; the periodic
// report (mem_audit_report_if_due) drains the counters. Categories are by host address: the linear
// view of physical chunks, registered D3D heap mappings, registered staging/upload rings, or other.
enum MemAuditCategory : u32 {
    MEM_AUDIT_CHUNK = 0, // linear view of physical chunks (title physical memory template)
    MEM_AUDIT_D3D_HEAP = 1,
    MEM_AUDIT_STAGING_RING = 2,
    MEM_AUDIT_OTHER = 3,
    MEM_AUDIT_CATEGORY_COUNT = 4,
};

// Classifies a host address for fault attribution. Lock-free apart from a try-lock on the registry
// (a contended try reports MEM_AUDIT_OTHER rather than blocking the faulting thread).
u32 mem_audit_classify(const void* addr);
// Registers a CPU-mapped consumer range for classification (kind is a MemAuditCategory other than
// CHUNK/OTHER). Fixed-size table; false when full or the range is invalid. Unregister by base.
bool mem_audit_register_range(const void* base, u64 size, u32 kind);
bool mem_audit_unregister_range(const void* base);
// Periodically (at most every 10 s, forced when `force`) logs committed-vs-bound bytes by consumer,
// chunk create/bind deltas and the fault counters drained since the last report. Cheap when not due:
// one tick read. Called from the memory report path.
void mem_audit_report_if_due(bool force);
// Counter snapshot for tests/diagnostics: copies the fault counters (category and outcome, total
// and handled, plus contended classifications). With drain, the live counters are exchanged to zero
// (the periodic report then sees only faults after the drain); without, they are read in place.
struct MemAuditSnapshot {
    u64 cat[MEM_AUDIT_CATEGORY_COUNT];
    u64 cat_handled[MEM_AUDIT_CATEGORY_COUNT];
    u64 outcome[5]; // pending-back, lazy-commit, allowed-retry, tracked, unclaimed
    u64 outcome_handled[5];
    u64 contended;
};
bool mem_audit_snapshot(MemAuditSnapshot* out, bool drain);
// Per-chunk bound pages now / high-water (audit), updated at bind/free under phys_lock. Chunk
// sections themselves are never released or decommitted by design, so per-chunk release/decommit
// bytes are always zero; frame frees show up as bound_now drops.
u64 mem_audit_chunk_bound_pages(u32 chunk);
u64 mem_audit_chunk_bound_peak_pages(u32 chunk);

// Virtual-address ownership history (diagnostics): a bounded ring of lifecycle events
// (reserve/commit/decommit/release/map/unmap/backed) for tracked ranges, so a host address fault
// recorded offline (e.g. a WPA Hard Faults VirtualAddress + timestamp) can be resolved to the
// owner that held it at that time, address reuse included. One event is appended per lifecycle
// change, never per fault: appending is a fixed-array write claimed with one interlocked increment
// plus a nonblocking try-lock and monotonic-seq check on the target slot (try-only, abort on
// contention: still no allocation, no blocking lock, no I/O), so the lazy-commit/backing hooks
// it reaches from the VEH stay
// within the handler's rules. The ring holds the newest MEM_VA_HISTORY_CAPACITY events; older
// events are overwritten and lookups before the oldest retained event report TRUNCATED rather than
// guessing. Timestamps are Windows FILETIME (100 ns since 1601) derived from QPC at append time
// (see mem_va_history_time_now); the CSV dump carries the clock anchor for QPC conversion.
// Each range lifetime keeps one generation id from its RESERVE to its RELEASE, so a reused address
// resolves to different generations at different times; COMMIT/DECOMMIT/MAP/UNMAP/BACKED events
// carry the lifetime's generation and only change the reported state within it. A section range
// has two lifetimes: the title view (its range generation) and our host view at `host`, which
// gets its own generation and RESERVE/COMMIT/RELEASE events, because faults on the host mapping
// (mem_backing_host_ptr readers) carry that separate VA. Desktop D3D12 DEFAULT-heap resources
// have no CPU mapping at all and are excluded by construction (no host VA can fault); title-facing
// heaps flow through xmem into the tracked ranges above, so they are deliberately not registered
// again here. Emulator-owned CPU mappings register through mem_audit_register_range (gpu_ring
// upload buffers, the page-table/address-directory singletons, the gpu_window mirror) -- those
// buffers live until process exit, so their lifetimes stay open-ended.
// Per-frame bind/discard and low-level placeholder split/remap never emit events (churn, already
// summarized by the audit counters); mapping events are the coalesced MAP spans a title asked
// for and the BACKED materialization of a pending page.
// Ring sizing, measured on the 2026-12-13 title run (run-20261213-032224, raw CSV deltas):
// peak 5,806 events/s over a 1 s sliding window inside the retained 6.62 s window only (the
// full-run instantaneous peak is unknown), 53,687 events in one ~10.2 s audit interval
// (~5,270/s); the whole run appended 212,936 events in ~194 s (~1,100/s average). A ring alone
// covering 5 minutes at that peak needs 5,806 * 300 = 1,741,800 events (about 93 MiB of
// slots), so retention past the ring comes from the incremental streamer below instead: this
// 65,536-slot ring (65,536 * 56 B = 3.5 MiB, touched only as appends reach it) is the streamer's
// lag tolerance -- ~11 s at the measured peak rate, ~60 s at the run average -- not the total
// retention. With the streamer disabled the ring keeps only the newest 65,536 events, exactly as
// before; the append path then costs one extra atomic load of the stream-enabled flag.
#define MEM_VA_HISTORY_CAPACITY 65536

enum MemVaCategory : u32 {
    MEM_VA_CAT_OTHER = 0,
    MEM_VA_CAT_CHUNK_LINEAR,
    MEM_VA_CAT_PLACEHOLDER,
    MEM_VA_CAT_LAZY,
    MEM_VA_CAT_SECTION,
    MEM_VA_CAT_VIRTUAL,
    MEM_VA_CAT_D3D_HEAP,
    MEM_VA_CAT_STAGING_RING,
    MEM_VA_CAT_COUNT,
};

enum MemVaAction : u32 {
    MEM_VA_RESERVE = 0,
    MEM_VA_COMMIT,
    MEM_VA_DECOMMIT,
    MEM_VA_RELEASE,
    MEM_VA_MAP,
    MEM_VA_UNMAP,
    MEM_VA_BACKED,
    MEM_VA_ACTION_COUNT,
};

struct MemVaEvent {
    u64 seq;                 // 1-based append order (0 = never written)
    u64 time_filetime100ns;  // event time, FILETIME 100 ns units
    u64 generation;          // lifetime (owner) id: shared by one range's RESERVE..RELEASE
    u64 base;
    u64 size;
    u32 category;            // MemVaCategory
    u32 action;              // MemVaAction
    u32 flags;               // MemRangeFlags of the range (0 for registered/chunk events)
};

// Current tracker-clock time (FILETIME 100 ns), for correlating lookups and tests.
u64 mem_va_history_time_now();

enum MemVaLookupStatus : u32 {
    MEM_VA_LOOKUP_FOUND = 0,
    MEM_VA_LOOKUP_NONE,
    MEM_VA_LOOKUP_TRUNCATED, // query time precedes the oldest retained event of a wrapped ring
    MEM_VA_LOOKUP_AMBIGUOUS, // more than one lifetime covered the address at that time
};

#define MEM_VA_LOOKUP_START_TRUNCATED 1u // the lifetime's RESERVE fell out of the ring

struct MemVaLookup {
    u32 status;          // MemVaLookupStatus
    u32 category;        // MemVaCategory of the (first) covering lifetime
    u32 state_action;    // MemVaAction: latest in-lifetime state event covering the address
    u32 lookup_flags;    // MEM_VA_LOOKUP_* bits
    u64 generation;      // lifetime id (first candidate when AMBIGUOUS)
    u64 generation2;     // second candidate's lifetime id when AMBIGUOUS (0 when none)
    u64 base;            // covering lifetime's base (first candidate when AMBIGUOUS)
    u64 size;            // covering lifetime's size
    u64 start_time;      // lifetime RESERVE time (0 when the start fell out of the ring)
    u64 start_seq;
    u64 last_time;       // time of the latest event applied for this lifetime/address
    u64 last_seq;
    u64 candidates;      // covering lifetimes at the query time (1 when FOUND, >1 when AMBIGUOUS)
};

// Resolves host address `addr` at FILETIME100ns `time`: the lifetime whose [RESERVE, RELEASE)
// interval contains the address at that time (start inclusive, release exclusive; ties at one
// timestamp resolve in seq order). Returns true when a candidate was found (FOUND or AMBIGUOUS).
bool mem_va_history_lookup(const void* addr, u64 time, MemVaLookup* out);

struct MemVaHistoryInfo {
    u64 capacity;
    u64 events_appended; // total appends since mem_init (the ring keeps the newest `capacity`)
    u64 oldest_seq;      // seq of the oldest retained event (0 when empty)
    u64 newest_seq;
    u64 oldest_time;     // FILETIME100ns of the oldest retained event (0 when empty/unreadable)
    u64 newest_time;
    bool truncated;      // events_appended exceeds capacity: pre-ring history is gone
    u64 streamed_seq;    // newest seq durably written to the stream file (0 = nothing streamed)
    u64 dropped_overflow; // appends refused because the streamer had not drained their slot yet
    bool streaming;      // the incremental streamer is running (producers refuse to overwrite
                         // slots past `streamed_seq`, so an unstreamed event is never silently
                         // overwritten; the refused append is counted in dropped_overflow and
                         // its seq appears as a flagged hole in the stream)
    bool stream_error;   // the streamer stopped on a write failure (producers no longer guarded)
    u64 stream_budget_end; // seq limit of the current/last stream session (0 = none started)
    bool stream_truncated; // the stream stopped at its seq budget; later events are not in it
};

void mem_va_history_info(MemVaHistoryInfo* out);
// Copies retained events, oldest first, into a caller buffer (up to `capacity`); returns the count
// copied and, when non-null, the seq of the first copied event. Events being overwritten while a
// dump races appends are skipped by seq validation. When `capacity` is smaller than the retained
// count the OLDEST retained events are copied and the newest retained ones are omitted (compare
// `first_seq` against mem_va_history_info to tell).
u64 mem_va_history_copy(MemVaEvent* out, u64 capacity, u64* first_seq);

// Emits the retained history as CSV (comment meta lines, header, one row per event, oldest first)
// through `emit`. Returns the number of event rows emitted. tools/correlate_va_history.py reads
// this format and resolves WPA Hard Faults rows against it. The dump is a snapshot
// [oldest_seq, newest_seq] taken at emit start: the header meta additionally reports
// ring_overwritten (events already overwritten before the snapshot window) and
// lost_since_previous_dump (events appended after the previous completed dump and overwritten
// before this one -- e.g. a submission stall with no report longer than the ring; those lifetimes
// are unrecoverable and are counted rather than silently omitted). The header also carries
// snapshot_time_filetime100ns, the dump's provable end: queries at/before it may resolve from
// retained rows even when they postdate the newest retained event, and queries after it are
// unknown to this dump. A "# va-history-end" trailer
// reports rows_emitted/first/last emitted seq, holes (snapshot seqs overwritten or torn while the
// dump raced appends; rows_emitted + holes is exactly the snapshot span), and
// events_after_snapshot (appends during the dump, excluded from it). A completed dump_csv counts
// as the previous dump for the next dump's lost_since_previous_dump.
typedef void (*MemVaHistoryEmit)(void* ctx, const char* line);
u64 mem_va_history_dump_csv(MemVaHistoryEmit emit, void* ctx);
// Incremental persistence (the SLUDGE_VA_HISTORY_DUMP path): a background thread drains the ring
// in bounded batches (at most 16,384 rows per flush) off the fault path and
// appends them to `path`, each batch closed by a "# va-history-chunk ... complete=1" line and
// flushed before the streamed watermark advances. When caught up and idle the streamer also
// writes checkpoint chunks (rows=0) carrying checkpoint_time_filetime100ns, captured before
// the seq read that proved caught-up, so idle periods still bound provable time. A session
// stops at a documented seq budget (2,000,000 seqs, over five minutes at the measured peak
// rate) with stream_truncated set in its trailer, bounding disk growth to the 140 MiB class
// (not a hard byte maximum: row width varies and checkpoint lines add more).
// Producers meanwhile refuse to overwrite a slot
// whose occupant has not been streamed yet (see MemVaHistoryInfo::streaming), so a submission
// stall cannot lose early events the way the periodic full rewrite could: the streamer keeps
// draining while submissions stall, and if it ever falls a whole ring behind, appends are
// dropped and counted (dropped_overflow / stream holes) instead of silently overwriting. A
// reader therefore sees rows only up to the last complete chunk; a torn tail after it (crash
// mid-batch) is uncommitted and the correlator drops and flags it. Restarting the streamer on
// the same path in the same process truncates the file back to the last complete chunk
// (interrupted-batch recovery) and resumes; a file left by another run (different clock
// anchors) is refused rather than appended to -- use a run-unique path. The thread starts
// lazily from mem_audit_report_if_due when the env var names a path (and at mem_init), runs
// until mem_va_history_stream_stop (also registered with atexit), and a write failure stops it
// and unguards producers instead of blocking them. When never started, nothing touches the
// filesystem and the append path stays one interlocked increment plus an enabled-flag load.
bool mem_va_history_stream_start(const char* path);
void mem_va_history_stream_stop();

// Writes the CSV dump to `path`, replacing any previous dump atomically: the dump is written to
// "<path>.tmp" in the same directory and renamed over `path`, so a reader or a crash sees the
// previous complete dump or the new one, never a half-truncated rewrite; on any failure the temp
// is removed, the previous dump is left intact, and false is returned (a concurrent call also
// returns false immediately instead of sharing the temp). Explicit diagnostic call only: the
// audit report invokes it when SLUDGE_VA_HISTORY_DUMP names a path, otherwise nothing touches
// the filesystem.
bool mem_va_history_write_csv(const char* path);

// Virtual ranges ------------------------------------------------------------------------------

// Address constraints for new reservations (0 = no constraint).
struct MemAddressLimits {
    u64 lowest;
    u64 highest; // inclusive upper bound of the whole range
    u64 alignment;
};

// Reserves a placeholder range for later physical page mapping.
void* mem_reserve_placeholder(u64 size, const MemAddressLimits& limits, u32 range_flags, u32 protect,
                              u64 xflags);

// Reserves a placeholder range, allocates physical pages for all of it and maps them: committed
// memory that is explicitly backed by physical page frames.
void* mem_alloc_physical_backed(u64 size, const MemAddressLimits& limits, u32 range_flags, u32 protect,
                                u64 xflags);

// Reserves (+ optionally commits) ordinary memory with address constraints. Returns nullptr on
// failure. Ranges with MEM_RANGE_GPU are registered. Large commits are only reserved and get
// committed as they are touched, like mapped physical frames (see mem_map_physical).
//
// New GPU-visible ranges are views of a section, which the GPU sees through a second view of ours
// (MemBlock::host): heaps opened over memory lock its pages, and pages locked that way can't have
// their protection changed, so the title's own addresses must never be the ones locked. Sections
// can't decommit: decommitting part of such a range keeps it committed.
void* mem_alloc_virtual(void* base, u64 size, u32 alloc_type, u32 protect, const MemAddressLimits& limits,
                        u32 range_flags, u64 xflags);

// Maps page frames (by page number) into a placeholder range. pfns == nullptr unmaps. Each page
// may be at a different address (scatter) when `vas` is given; otherwise pages are consecutive from
// `va`.
//
// Mapped frames are backed by memory only when their pages are first touched: CPU accesses are
// caught and handled transparently, but anything that reaches title memory without faulting in user
// mode (kernel I/O, the GPU) must call mem_prepare first.
bool mem_map_physical(void* va, u64 count, const u64* pfns);
bool mem_map_physical_scatter(void* const* vas, u64 count, const u64* pfns);

// Reserves [va, va + size) and shows the memory mapped at `source` (in a placeholder range) there too, at any
// distance that is a multiple of 4 KiB. The frames are backed at once and must stay mapped at `source`.
// Writes to a frame that shows only in part (the first, when `source` isn't on a page frame) aren't tracked
// here. Never released.
bool mem_map_shifted(void* va, const void* source, u64 size);

// Backs anything committed or mapped by the title but not backed yet under [addr, addr + size) (see
// mem_alloc_virtual and mem_map_physical).
void mem_prepare(const void* addr, u64 size);

// Releases a range created by the functions above. Returns false if `base` isn't one of ours.
bool mem_release(void* base);

// Decommits pages inside a tracked non-placeholder, non-section virtual range and updates commit tracking.
bool mem_decommit_virtual(void* base, u64 size);

// Notes that the title changed host page protection on a tracked non-placeholder range directly.
void mem_note_custom_protect(const void* addr);

// Copies the description of the range containing `addr`; false if it isn't tracked.
bool mem_query_range(const void* addr, MemRange* out);

// A block of title memory backed by one contiguous block of a single host allocation, which is what
// a GPU heap can be opened over: a whole ordinary range, or in a placeholder range the longest run
// of pages around an address that map consecutive frames of one chunk (seen through the linear
// view).
struct MemBlock {
    u8* base; // title address
    u64 size;
    u8* host; // host address of the same memory
};

// The block holding `addr`. False if `addr` isn't tracked or isn't mapped.
bool mem_backing_block(const void* addr, MemBlock* out);

// Like mem_backing_block for placeholder ranges, without requiring CPU virtual backing (mem_prepare):
// returns true if every page of [addr, addr + size) maps to an already-bound physical frame and those
// frames are contiguous within a single physical memory chunk. Never binds unbound frames or maps views.
bool mem_bound_physical_block(const void* addr, u64 size, MemBlock* out);

// Host pointer to [va, va + size) inside a non-placeholder range (the section's host view, or `va`
// itself for an ordinary virtual range): with `bind`, backs/commits lazy pages first; without `bind`,
// returns nullptr if any host page in [va, va + size) isn't committed yet (never commits).
// Returns nullptr for placeholder ranges or untracked/out-of-bounds addresses.
u8* mem_backing_host_ptr(const void* va, u64 size, bool bind);

// Expands [lo_in, hi_in) within the non-placeholder tracked range containing `addr` across adjacent
// already-committed `step`-sized slices (host-page aligned; `step` is rounded up to a host page,
// saturating instead of wrapping) up to `max_span` bytes (at least `hi_in - lo_in`): the same step
// rule for fully committed ranges and bitmap-tracked ones. Never commits any new pages. Returns
// false for placeholder ranges, untracked addresses, or invalid bounds.
bool mem_committed_span(const void* addr, u64 lo_in, u64 hi_in, u64 step, u64 max_span, u64* lo_out,
                        u64* hi_out);

// The frames mapped at `count` pages from `va` in a placeholder range, by page number
// (MEM_INVALID_PFN where nothing is mapped). False if the pages aren't all in one placeholder range.
bool mem_frames_at(const void* va, u64 count, u64* pfns);

// Whether this GPU range has no other title addresses for its bytes. Physical mappings
// must be checked again after a mapping change. Never binds or commits a page.
bool mem_unique_gpu_span(const void* va, u64 bytes, bool* physical);

// Whether every page of [addr, addr + size) is tracked and has memory: committed, or mapped frames.
bool mem_is_mapped(const void* addr, u64 size);

// Whether any page of [addr, addr + size) is tracked and has memory: committed, or mapped frames.
bool mem_any_mapped(const void* addr, u64 size);

// Fills `bitmap` (at least `((ALIGN_UP((u64)addr + size, MEM_PAGE_SIZE) - ALIGN_DOWN((u64)addr, MEM_PAGE_SIZE)) / MEM_PAGE_SIZE + 63) / 64`
// words) with 1 bit per MEM_PAGE_SIZE page overlapping [addr, addr + size): bit `i` is set iff page `i`
// is tracked and has memory (committed, or mapped frame). Returns the number of mapped pages.
u64 mem_mapped_pages(const void* addr, u64 size, u64* bitmap);

// Streaming copy into write-combined (WC) upload memory using AVX2 non-temporal stores + sfence.
void mem_copy_wc(void* dst, const void* src, u64 size);
// Unfenced variant for batched WC copies; caller must issue mem_wc_fence() before GPU submission.
void mem_copy_wc_nofence(void* dst, const void* src, u64 size);
void mem_wc_fence();

// Copies [src, src + size) of title memory into `dst` in coalesced contiguous runs: pending unbound
// frames read as zero without backing them, pending bound non-taken frames copy directly from physical
// memory without backing them, unmapped bytes are zeroed when `zero_unmapped` is true (left untouched
// otherwise), and memory locks are never held across faults or title-address reads. With `fence = false`,
// callers batching multiple WC copies must issue mem_wc_fence() before GPU submission.
void mem_copy_mapped(u8* dst, const void* src, u64 size, bool zero_unmapped, bool fence = true);

// 2D strided variant of mem_copy_mapped: resolves source runs across all rows in batched lock acquisitions.
void mem_copy_mapped_2d(u8* dst, u64 dst_pitch, const void* src, u64 src_pitch, u64 row_bytes, u32 rows,
                        bool zero_unmapped, bool fence = true);

// Whether any page of [addr, addr + size) shows a frame that isn't bound to memory yet (see
// mem_map_physical): nothing has written it through any address, so it reads as zero. Readers that only need its contents (texture uploads)
// take zeros instead of touching it, which would back the frames of its whole slice.
bool mem_any_pending(const void* addr, u64 size);

struct MemChange {
    const u8* base;
    u64 size;
};
// Called after GPU backing is installed, page mappings change, or a tracked range is released, with all the
// spans one call changed: titles map pages all over in one call, so locks are taken once for all of them.
// Called without memory locks held, possibly from any thread; must be cheap. Listeners are added once each,
// from one thread at a time.
typedef void (*MemMappingListener)(const MemChange* changes, u32 count);
void mem_add_mapping_listener(MemMappingListener listener);

// Write watches: the memory under [base, base + size) of tracked title memory becomes read-only until
// the first write into one of its pages, which ends the watch and reports its range (as armed) to the
// write listener. Watches are on memory, not addresses: mapped frames can show at several addresses (the
// console's physical pages), and a write through any address showing a watched page ends the watch,
// whose pages then become writable at every address (those no other watch or trap needs). Protection
// is per host page, so a write next to a watched range on one of its pages ends it too. GPU-only and
// read-only memory needs no protection: the CPU can't write it. Watches survive views being remapped
// over the same frames; they end unreported when other frames are mapped at their range (mapping
// listeners get that change). Writes through our own views of the memory (for the GPU) and by the
// kernel aren't seen: kernel I/O into title memory ends the watches first (mem_end_write_watches),
// since its writes would fail rather than fault, and gives taken pages there back first. Watches belong
// to a client (any number naming the caller): arming a range the same client watches already does
// nothing, and unwatching ends that client's watch only.
enum MemWriteKind {
    MEM_WATCH_ENDED,  // a write ended the watch armed over [base, base + size)
    MEM_DEVICE_WROTE, // a device finished writing [base, base + size) (see mem_expect_device_writes)
    MEM_WATCH_DROPPED, // other memory was mapped where the watch over [base, base + size) was: it ended
                       // without a write (the memory it watched may be written unseen from now on)
    MEM_DEVICE_WROTE_FRAMES, // a device finished writing page frames: `size` bytes from the frame with page
                             // number `base` (a frame span, see MemSpan), wherever they show
    MEM_STORE_SERVED, // a store went around a watch that stays armed, to the host page at `base` (see
                      // mem_serve_stores); sent after the store, to that client's listener only
};
#define MEM_WRITE_ALL_CLIENTS 0xFFFFFFFFu
typedef void (*MemWriteListener)(u64 base, u64 size, MemWriteKind kind); // called without memory locks held
// When `client != MEM_WRITE_ALL_CLIENTS`, MEM_WATCH_ENDED and MEM_WATCH_DROPPED are delivered only for
// watches armed by that `client`; MEM_DEVICE_WROTE / MEM_DEVICE_WROTE_FRAMES are always delivered.
void mem_add_write_listener(MemWriteListener listener, u32 client = MEM_WRITE_ALL_CLIENTS);
void mem_remove_write_listener(MemWriteListener listener);
// From now on stores of patched title code (core/store_patch) and of the copy routines below to pages
// only `client`'s watches protect don't end the watches: the store goes to our own view of the memory and
// is reported as MEM_STORE_SERVED. Other stores end the watches as always. Pages taken (mem_take_pages,
// mem_watch_and_take_batch) never get such a store after the call returns, and every one before it was
// reported by then.
void mem_serve_stores(u32 client);
u64 mem_stores_served();
// The client took the MEM_STORE_SERVED reports sent so far and will read the memory after this call: a
// page is reported once between two such calls however many stores reach it.
void mem_served_reports_taken();
// Whether a page of [addr, addr + size) may be write-watched: a hint read without locks, right often
// enough to choose a path by (false for memory nobody watches).
bool mem_write_watched_hint(const void* addr, u64 size);
// memmove and memset into memory that may be write-watched: watched pages a served store may reach are
// written through our own view and reported (MEM_STORE_SERVED); the rest is written as usual.
void mem_copy_around_watches(void* dst, const void* src, u64 size);
void mem_fill_around_watches(void* dst, u8 value, u64 size);
// Snapshot only. A matching watch with pending page protection still needs the normal arm path.
bool mem_write_watch_armed(const void* base, u64 size, u32 client = 0);
void mem_watch_writes(const void* base, u64 size, u32 client = 0);

// Ends the watch armed for exactly [base, base + size), unreported (its user is gone).
void mem_unwatch_writes(const void* base, u64 size, u32 client = 0);

// The memory under [base, base + size) is about to be written without faults (kernel I/O): the
// watches on its pages end and are reported.
void mem_end_write_watches(const void* base, u64 size);

// Gives back any taken host pages in [base, base + size) (calling the taken listener so GPU writes
// land in title memory first) without ending read-only write watches. For device writes that go
// through our own linear physical-memory view rather than the title's VA.
void mem_flush_taken_pages(const void* base, u64 size);

// Device writes: title memory that something other than the CPU writes (DirectStorage requests),
// finishing when `done` is signaled. Until then mem_device_writes_pending reports the memory; once
// mem_poll_device_writes finds `done` signaled (and closes it), the spans are reported to the write
// listener (MEM_DEVICE_WROTE). `done` ownership transfers to the poller (it is closed after
// completion); either reset mode works, as pollers wait on it only under the exclusive lock, in
// the same hold that pops a signaled group.
// Spans are title addresses, or with `frames` set page frames: `base` the page number of the first
// frame, `size` bytes of consecutive frames. Devices writing frames through our view of physical
// memory name the frames: wherever the title shows them, then or later, they were written
// (MEM_DEVICE_WROTE_FRAMES).
struct MemSpan {
    u64 base;
    u64 size;
    bool frames;
};
void mem_expect_device_writes(void* done, const MemSpan* spans, u32 count);
// Same as mem_expect_device_writes, polled via userspace callbacks instead of a kernel event handle.
// `is_done(ctx, token)` may be called concurrently, under a shared lock, until it returns true:
// it must not block, must not call back into mem_*, and must be level-triggered (observing
// completion must not consume it). `release(ctx, token)` is called exactly once, without memory
// locks held, after `is_done` returned true.
typedef bool (*MemDevicePollFn)(void* ctx, u64 token);
typedef void (*MemDeviceReleaseFn)(void* ctx, u64 token);
void mem_expect_device_writes_polled(MemDevicePollFn is_done, MemDeviceReleaseFn release, void* ctx,
                                     u64 token, const MemSpan* spans, u32 count);
// Whether device writes into [base, base + size) haven't finished. Doesn't report finished ones.
bool mem_device_writes_pending(u64 base, u64 size);
// Whether device writes into the page frame with page number `pfn` haven't finished.
bool mem_device_writes_pending_frame(u64 pfn);
// Whether device writes are outstanding at all; cheap.
bool mem_device_writes_outstanding();
// Changes whenever device writes finish, before they stop counting as pending: what was put off because
// some were pending is worth another look once it differs from its value before that look.
u32 mem_device_writes_finished();
// Reports the device writes that finished.
void mem_poll_device_writes();

// Runs `fn` while no store of the title's lands in [base, base + size) of one GPU memory section: threads
// storing there wait until it is done. Returns false without calling `fn` if a device is writing there
// or the range cannot be protected. The memory system is locked: `fn` can't use it.
bool mem_with_writes_held(const void* base, u64 size, void (*fn)(void* context), void* context);

// The title addresses showing the page frame with page number `pfn`: up to `max` of them in `vas`,
// returning how many there are.
u32 mem_frame_addresses(u64 pfn, u64* vas, u32 max);

// Store traps: every CPU store into [base, base + size) of tracked title memory is reported to the
// store listener right after it completes, for values something else waits on (GPU work waiting for a
// counter the CPU writes). The pages stay read-only: a store faults, runs alone with its page writable
// (single-stepped), and the page is protected again before the report. Like watches, traps are on
// memory: stores through any address showing it are reported. Stores to the same pages outside the
// range are reported too (the listener checks the values); stores through our views and by the
// kernel aren't seen. Traps last until mem_untrap_stores or until the range is released: every store
// to their pages costs two exceptions, and kernel writes there fail, so they should be short-lived.
typedef void (*MemStoreListener)(u64 base, u64 size); // called on the storing thread, no locks held
void mem_set_store_listener(MemStoreListener listener);
void mem_trap_stores(const void* base, u64 size);
// Ends the trap armed for exactly [base, base + size).
void mem_untrap_stores(const void* base, u64 size);

// Pages taken from the CPU: no access at any address showing the same memory until they are given
// back. For memory another copy of which is newer (written by the GPU in video memory): the first
// access calls the taken listener with the address (no locks held, on the accessing thread), which
// brings the page up to date through another view of it (mem_physical_ptr, a section's host view) and
// gives it back; then the access retries. Pages are host pages; memory the CPU can't access isn't
// taken. Write watches covering taken pages stay armed: given back, such pages are read-only again.
typedef void (*MemTakenListener)(const void* addr);
void mem_set_taken_listener(MemTakenListener listener);
// True if this call took every page of the range (none was taken already).
bool mem_take_pages(const void* base, u64 size);
void mem_give_pages(const void* base, u64 size);

// Access watches: no access to the host pages of [base, base + size) of tracked title memory, at any address
// showing them, until the CPU next reaches each one: its watch ends, the listener hears of it, and the access
// goes on (a read tells whoever armed it that the CPU reads the memory). Independent of write watches and
// taken pages, which act on the access as always. Ended by kernel I/O into the pages too (see
// mem_end_write_watches), as a write.
typedef void (*MemAccessListener)(u64 base, u64 size, bool read); // no locks held, on the accessing thread
void mem_set_access_listener(MemAccessListener listener);
void mem_watch_accesses(const void* base, u64 size);

// Batched watch + take over `count` ranges under one lock acquisition and at most two merged
// protection passes (LEVEL_NONE for takes, LEVEL_READ for non-taken watches). When `taken_out` is
// non-null, `taken_out[i]` is set to true iff `ops[i].take` is true and every page of that op was
// newly taken (matching mem_take_pages); otherwise false. When `watched_out` is non-null,
// `watched_out[i]` tells whether `watch_client` already watched exactly that op's range when the batch
// ran (watching ops only): one that watched it before and doesn't any more had its watch ended by a
// write, whose report may not have arrived yet. Watches and takes happen under one lock, so no write
// slips in between that answer and the pages being taken. An `unwatch` op (neither watching nor taking)
// ends `watch_client`'s watch over exactly its range, unreported, as mem_unwatch_writes does, before any
// watch of the batch is armed: a caller laying its watches out anew over the same pages ends the old ones
// and arms the new ones with no moment between in which a write goes unseen. Its `watched_out` tells
// whether the watch was still there to end (one gone was ended by a write, as above).
struct MemWatchTakeOp {
    const void* base;
    u64 size;
    bool watch;
    bool take;
    bool unwatch;
};
void mem_watch_and_take_batch(const MemWatchTakeOp* ops, u32 count, u32 watch_client, bool* taken_out,
                              bool* watched_out = nullptr);

// GPU protection of graphics memory, per page: titles give pieces of a range a graphics protection of their
// own, and GPU work can't write pages the title made GPU read-only (on the console such a write faults), so
// the GPU's copy of them never needs to go back to the CPU. Pages are writable until recorded otherwise.
// Records [base, base + size) (clipped to the range holding `base`) as GPU read-only or writable: a page
// partly read-only stays writable (another piece may share it), except the range's last page. A change to
// pages that may already be mapped is reported to the protection listener.
void mem_set_gpu_protection(const void* base, u64 size, bool read_only);
// Whether the title made the page at `addr` GPU read-only.
bool mem_gpu_read_only(const void* addr);
// Called (no memory locks held) after the GPU protection of pages in [base, base + size) changed.
typedef void (*MemProtectionListener)(const u8* base, u64 size);
void mem_set_gpu_protection_listener(MemProtectionListener listener);

// Changes the host protection used for future mappings in the range containing `addr`. A range given
// CPU access this way is CPU-accessible from then on (MEM_RANGE_CPU_ACCESS).
void mem_set_range_protect(const void* addr, u32 protect);

// The placeholder range containing `addr` owns the pages mapped in it from now on (MEM_RANGE_OWNS_PAGES).
// Nothing may be mapped there yet.
void mem_set_range_owns_pages(const void* addr);
bool mem_is_tracked(const void* addr);

// Graphics address window reported to the title (D3D12 virtual memory configuration).
void mem_set_gpu_window(u64 lowest, u64 highest);
void mem_gpu_window(u64* lowest, u64* highest);
