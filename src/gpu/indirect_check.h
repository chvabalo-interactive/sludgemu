#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Indirect records checked against desktop limits on the GPU (shaders/indirect_check.hlsl). Titles write
// indirect arguments with GPU work, and work we can't translate leaves its outputs unwritten: consumers
// then read leftover data as arguments. Desktop drivers don't check them (a dispatch of 2^30 groups, a
// draw of a billion indices hangs the device), so before an ExecuteIndirect a small compute pass copies
// the records into memory of our own, zeroing those outside the limits, and ExecuteIndirect reads the
// copies. Zeroed records are counted on the GPU and logged once per kind, so nothing is hidden.
//
// Limits (exact desktop limits, or what the console's own work rules out):
//   dispatch       - a dimension above 65535 groups (D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION),
//                    except X on GPUs that run wider grids (gpu_indirect_check_wide_dispatch): there up to
//                    2^20 groups in all.
//   mesh dispatch  - a dimension above 65535 groups, or more than one row (y or z other than 1): console
//                    mesh dispatches are one row of groups (see list_dispatch_mesh). Rows of more than
//                    65535 groups are zeroed rather than split: a split record would be a 2-D grid of
//                    whole rows, and translated programs have no group count to stop the groups past
//                    the row's end with.
//   indexed draw   - indices past the end of the bound index buffer (first index + index count).
//   draw           - INDIRECT_CHECK_MAX_VERTICES or more vertices per instance.
//   both draws     - instance counts are clamped so that vertices times instances stay at most
//                    INDIRECT_CHECK_MAX_DRAWN.
// Records of empty work (no indices, vertices, instances or groups) are written as all zeros and not
// counted: producers write them for culled work and leave the other fields as they were, and desktop
// hardware, unlike console hardware, may walk a billion instances of a draw of no vertices.
// Nothing on desktop or console limits draw sizes, but a record that size isn't one the title wrote: it is
// what a producer left in memory it didn't fill (float bits read as counts), and a draw of billions of
// vertices outlives the GPU's timeout. The bounds sit far above what one console draw does.
#define INDIRECT_CHECK_MAX_VERTICES (1u << 23)
#define INDIRECT_CHECK_MAX_DRAWN    (1u << 26)

enum IndirectCheckKind : u32 {
    INDIRECT_CHECK_DRAW_INDEXED,
    INDIRECT_CHECK_DISPATCH,
    INDIRECT_CHECK_DISPATCH_MESH,
    INDIRECT_CHECK_DRAW,
    INDIRECT_CHECK_KINDS,
};

// Records one pass checks: one thread per record, one dispatch.
#define INDIRECT_CHECK_MAX_RECORDS (65535u * 64u)

// Makes the pipeline and the counters. Once, with the device; false (logged) if they can't be made.
bool gpu_indirect_check_init(ID3D12Device* device);

// Whether dispatch records may be wider than 65535 groups in X (up to 2^20 groups in all): the device's
// hardware runs them, as console hardware does.
bool gpu_indirect_check_wide_dispatch();
void gpu_indirect_check_shutdown();

// Bytes of one checked record (the desktop command signature's stride): 20 for indexed draws, 16 for draws,
// 12 for dispatches.
u32 gpu_indirect_check_record_bytes(IndirectCheckKind kind);
// Bytes the checked copies of `max_count` records take: the records, then the record count.
u64 gpu_indirect_check_bytes(IndirectCheckKind kind, u32 max_count);

struct IndirectCheck {
    IndirectCheckKind kind;
    u64 records;     // desktop GPU address of the first record (4-byte aligned)
    u32 stride;      // bytes from one record to the next (a multiple of 4)
    u32 max_count;   // at most INDIRECT_CHECK_MAX_RECORDS
    u64 count;       // desktop GPU address of the record count, or 0 for max_count records
    u32 index_limit; // indexed draws: indices in the bound index buffer (0 without one)
    // Receives the checked copies (gpu_indirect_check_bytes): the records from `offset`, then the record
    // count (the count buffer's, clamped to max_count; written only with a count buffer). A buffer
    // allowing unordered access, used by nothing else until ExecuteIndirect read it.
    ID3D12Resource* destination;
    u64 offset; // 16-byte aligned
};

// Records the check of `c` on `list` (direct or compute), then a barrier making the copies ExecuteIndirect's
// arguments. Sets its own compute root signature and pipeline: the caller sets its own again. Barriers
// before must make the records readable by compute shaders (barriers.cpp gives indirect argument reads
// the check's access). False if the pipeline isn't there.
bool gpu_indirect_check(ID3D12GraphicsCommandList7* list, const IndirectCheck& c);

// --- batched checks ---
//
// A pass per ExecuteIndirect costs a pipeline switch, the title's pipeline and root arguments set again,
// and a barrier draining the GPU, thousands of times a second. Checks of consecutive ExecuteIndirects
// whose records nothing can change in between share one pass instead: the first records the pass
// reading a table of checks in upload memory (an ExecuteIndirect of our own, one dispatch per entry
// with the entry's root arguments) and one barrier; later ones only append entries to the table, which
// the CPU fills while recording and the GPU reads once the list runs. The pass runs where the first
// ExecuteIndirect of the batch is, so the caller ends the batch wherever later work could change what
// records hold (barriers, memory writes, list splits): a checked record is then what its ExecuteIndirect
// would have read. The checked copies are only read as indirect arguments after the one barrier, so
// nothing flips per call.
//
// Table: INDIRECT_CHECK_BATCH_HEADER bytes holding the entry count (a dword), then entries of
// INDIRECT_CHECK_BATCH_ENTRY bytes, 64-byte aligned like the table.
#define INDIRECT_CHECK_BATCH_HEADER 64
#define INDIRECT_CHECK_BATCH_ENTRY  64
#define INDIRECT_CHECK_BATCH_MAX    1024 // entries one table holds at most

// Whether batched checks can be recorded (the pass's command signature exists).
bool gpu_indirect_check_batching();
// Whether batched checks can be recorded on async compute queues (disabled on AMD GPUs where PAL's
// multi-argument ExecuteIndirect command generator + global barrier before DispatchIndirect hangs).
bool gpu_indirect_check_compute_batching();

// Writes the check of `c` as entry `index` of `table` (CPU-written memory the GPU reads once the list
// runs), and `index` + 1 as the table's entry count. False (nothing written) for checks
// gpu_indirect_check refuses.
bool gpu_indirect_check_batch_put(u8* table, u32 index, const IndirectCheck& c);

// Records the pass checking the entries of the table at `offset` in `table` (an upload heap buffer,
// INDIRECT_CHECK_BATCH_HEADER + `capacity` entries long) on `list`, then a barrier making every copy it
// wrote ExecuteIndirect's arguments. Entries can be put until the list runs, up to `capacity`. Sets its
// own compute root signature and pipeline, as gpu_indirect_check. False if batching isn't available.
bool gpu_indirect_check_batch_begin(ID3D12GraphicsCommandList7* list, ID3D12Resource* table, u64 offset,
                                    u32 capacity);

// Every few seconds (or now, with `force`): records a copy of the zeroed-record counters on `list`, for
// the CPU to read later without waiting, and logs kinds that turned up zeroed records since the last look.
void gpu_indirect_check_report(ID3D12GraphicsCommandList7* list, bool force);

// Checks recorded so far: in a pass of their own, put in batches, and batch passes (each saves its
// batch's other checks a pass and a barrier).
struct IndirectCheckStats {
    u32 per_call;
    u32 batched;
    u32 batches;
};
void gpu_indirect_check_stats(IndirectCheckStats* out);

// Records zeroed so far, per kind, as the copies the GPU has finished show them.
void gpu_indirect_check_counts(u32 out[INDIRECT_CHECK_KINDS]);
