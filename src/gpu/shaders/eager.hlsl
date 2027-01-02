// Eager units (gpu/eager_units.h): the passes that keep their tiles and title memory in step.
//
// The eager part of the miss record's buffer (SHADER_EAGER_OFFSET in shader/translate.h) is at u1, from
// EAGER_SUMMARY: a summary dword per slot (a bit per 4 KiB of its page holding a written dword), then a
// bitmap per slot (a bit per dword).
//
// The eager units' descriptor heap holds two raw views per slot: its tile (at 2 * slot) and its page of
// title memory, through a window (at 2 * slot + 1). The passes reach them through the heap directly, so
// one dispatch serves every slot.
//
// cs_flush: each group owns a stripe of live slots (group.x + lane * p.a) and a slice of each slot's
// 16 x 4 KiB parts (group.y, p.b groups per slot). It atomically claims its parts of any dirty slot's
// summary with InterlockedAnd, then cooperatively streams changed dwords in 1 KiB chunks (64 threads)
// from the tile to title memory and the slot's snapshot (u2).
// cs_sync (one group per selected 4 KiB, not a serial loop per slot): the slot's snapshot
// holds what the tile and title memory last agreed on. A dword of title memory that differs from it was
// written by the CPU since: it goes to the tile. A dword of the tile that differs from it was written by GPU
// work (one that noted nothing, or whose flush hasn't run yet): it goes to title memory. Either way the
// snapshot takes the new value. GPU work running meanwhile on other queues (the page tables' queue doesn't
// wait for it) loses nothing: a dword it writes later than the pass reads it still differs from the
// snapshot. A dword both wrote is the CPU's (the title raced its own GPU work there). Parts marked for
// fill just joined the unit's reach: no GPU work wrote them, and the tile and the snapshot
// hold nothing of them, so title memory goes to both as it is.

// cs_mark (written by copies and other non-shader writes): notes the dwords of [a + b << 32, + c bytes)
// that are in eager units, as translated stores do.

#define PASS_SIGNATURE                                                                                       \
    "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=3, b0), SRV(t0), "        \
    "UAV(u1), UAV(u2)"
#define MARK_SIGNATURE "RootConstants(num32BitConstants=3, b0), UAV(u1)"
#define SNAPSHOT_BYTES 65536 // per slot

// As SHADER_EAGER_SUMMARY_OFFSET, SHADER_EAGER_BITS_OFFSET, SHADER_EAGER_SLOT_BITS_BYTES and
// GPU_EAGER_SLOTS, relative to u1's start (the miss record's buffer): passed in by the host build (-D)
// to stay in step.
#ifndef EAGER_SUMMARY
#error EAGER_GRANULES, EAGER_BLOCKS, EAGER_BLOCK_BYTES, EAGER_SUMMARY, EAGER_BITS, EAGER_SLOT_BITS and EAGER_SLOTS come from the build
#endif

struct Params {
    uint a; // cs_mark: address, low half; cs_flush: X group count (stride between slots)
    uint b; // cs_mark: high half; cs_flush: Y group count (part stripes per slot, divisor of 16)
    uint c; // cs_mark: bytes
};

ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer list : register(t0); // cs_flush: a dword per slot + live high watermark at EAGER_SLOTS; cs_sync: entries
#ifdef EAGER_FLUSH
// cs_flush pre-checks EAGER_SUMMARY / EAGER_BITS with read-only loads before taking atomics: bypass L1
// so concurrent cross-queue writes remain visible without issuing atomic RMWs on clean slots.
globallycoherent RWByteAddressBuffer eager : register(u1);
#else
RWByteAddressBuffer eager : register(u1);
#endif
RWByteAddressBuffer snapshots : register(u2); // SNAPSHOT_BYTES per slot

groupshared uint g_words[32];
groupshared uint g_active;
groupshared uint g_word_mask;
groupshared uint g_summaries[32];

void flush_slot_64(uint t, uint slot, uint summary) {
    RWByteAddressBuffer tile = ResourceDescriptorHeap[slot * 2];
    RWByteAddressBuffer mem = ResourceDescriptorHeap[slot * 2 + 1];
    uint q = t >> 3;        // 0..7: which of the 8 bitmap words in a 1024-byte chunk
    uint shift = (t & 7) * 4;
    while (summary != 0) {
        uint part = firstbitlow(summary); // 4 KiB of the page
        summary &= summary - 1;
        uint word_mask;
        if (WaveGetLaneCount() >= 32) {
            if (t < 32) {
                uint word = 0;
                uint bit_addr = EAGER_BITS + slot * EAGER_SLOT_BITS + (part * 32 + t) * 4;
                if (eager.Load(bit_addr) != 0)
                    eager.InterlockedExchange(bit_addr, 0, word);
                g_words[t] = word;
                uint wm = WaveActiveBallot(word != 0).x;
                if (t == 0)
                    g_word_mask = wm;
            }
            GroupMemoryBarrierWithGroupSync();
            word_mask = g_word_mask;
        } else {
            if (t == 0)
                g_word_mask = 0;
            GroupMemoryBarrierWithGroupSync();
            if (t < 32) {
                uint word = 0;
                uint bit_addr = EAGER_BITS + slot * EAGER_SLOT_BITS + (part * 32 + t) * 4;
                if (eager.Load(bit_addr) != 0)
                    eager.InterlockedExchange(bit_addr, 0, word);
                g_words[t] = word;
                if (word != 0)
                    InterlockedOr(g_word_mask, 1u << t);
            }
            GroupMemoryBarrierWithGroupSync();
            word_mask = g_word_mask;
        }

        // Visit only non-empty 1024-byte chunks (8 bitmap words = 64 uint4s = 1 per thread).
        // Active lanes stream contiguous 1 KiB bursts while clean chunks are skipped via ctz.
        if (word_mask != 0) {
            uint m = word_mask;
            m |= m >> 1;
            m |= m >> 2;
            m |= m >> 4;
            uint chunks = m & 0x01010101u;
            uint part_at = part * 4096 + t * 16;
            uint snap_base = slot * SNAPSHOT_BYTES;
            while (chunks != 0) {
                uint j = firstbitlow(chunks) >> 3; // 0..3
                chunks &= chunks - 1;
                uint w = g_words[j * 8 + q];
                uint bits = (w >> shift) & 15;
                uint at = part_at + j * 1024;
                uint snap = snap_base + at;
                // Dwords the GPU wrote with the value title memory and the tile last agreed on (the snapshot) are
                // left alone: title memory holds that value already, or a newer one the CPU wrote, which wins as
                // in cs_sync. GPU work often writes the same values again, and stores to title memory are the
                // slow part of the pass.
                if (bits == 15) {
                    // All four written (the usual case: GPU work rewrites whole buffers): one 16-byte store, which
                    // reaches title memory as part of a full burst rather than as four separate writes.
                    uint4 v = tile.Load4(at);
                    if (any(v != snapshots.Load4(snap))) {
                        mem.Store4(at, v);
                        snapshots.Store4(snap, v);
                    }
                } else if (bits != 0) {
                    uint4 v = tile.Load4(at);
                    uint4 s = snapshots.Load4(snap);
                    [unroll] for (uint k = 0; k < 4; k++) {
                        if (((bits >> k) & 1) && v[k] != s[k]) {
                            mem.Store(at + k * 4, v[k]);
                            snapshots.Store(snap + k * 4, v[k]);
                        }
                    }
                }
            }
        }
        // Keep g_words/g_word_mask intact across waves before the next part overwrites them.
        if (summary != 0)
            GroupMemoryBarrierWithGroupSync();
    }
}

[RootSignature(PASS_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_flush(uint t : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint high = list.Load(EAGER_SLOTS * 4);
    if (group.x >= high)
        return;
    // Partition each slot's 16 x 4 KiB parts across group.y so a few dirty 64 KiB slots still
    // fan out across multiple CUs and hide DRAM latency.
    uint part_groups = max(p.b, 1u);
    uint parts_per_y = 16u / part_groups;
    uint part_mask = parts_per_y >= 16u ? 0xFFFFu : (((1u << parts_per_y) - 1u) << (group.y * parts_per_y));
    // Distribute consecutive dirty slots across groups. No global append buffer or reset:
    // each live summary part bit is claimed atomically once per dispatch, even on replay.
    uint active;
    if (WaveGetLaneCount() >= 32) {
        if (t < 32) {
            uint slot = group.x + t * p.a;
            uint summary = 0;
            if (slot < high && list.Load(slot * 4) != 0) {
                uint sum_addr = EAGER_SUMMARY + slot * 4;
                if ((eager.Load(sum_addr) & part_mask) != 0) {
                    uint old_sum = 0;
                    eager.InterlockedAnd(sum_addr, ~part_mask, old_sum);
                    summary = old_sum & part_mask;
                }
            }
            if (summary != 0)
                g_summaries[t] = summary;
            uint act = WaveActiveBallot(summary != 0).x;
            if (t == 0)
                g_active = act;
        }
        GroupMemoryBarrierWithGroupSync();
        active = g_active;
    } else {
        if (t == 0)
            g_active = 0;
        GroupMemoryBarrierWithGroupSync();
        if (t < 32) {
            uint slot = group.x + t * p.a;
            uint summary = 0;
            if (slot < high && list.Load(slot * 4) != 0) {
                uint sum_addr = EAGER_SUMMARY + slot * 4;
                if ((eager.Load(sum_addr) & part_mask) != 0) {
                    uint old_sum = 0;
                    eager.InterlockedAnd(sum_addr, ~part_mask, old_sum);
                    summary = old_sum & part_mask;
                }
            }
            if (summary != 0) {
                g_summaries[t] = summary;
                InterlockedOr(g_active, 1u << t);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        active = g_active;
    }
    if (active == 0)
        return;
    for (; active != 0; active &= active - 1) {
        uint bit = firstbitlow(active);
        flush_slot_64(t, group.x + bit * p.a, g_summaries[bit]);
        // Keep g_summaries/g_words intact before looping into another dirty slot in this group.
        if ((active & (active - 1)) != 0)
            GroupMemoryBarrierWithGroupSync();
    }
}

[RootSignature(PASS_SIGNATURE)]
[numthreads(256, 1, 1)]
void cs_sync(uint t : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint entry = list.Load(group.x * 4);
    uint slot = entry >> 5;
    uint at = (entry & 15) * 4096 + t * 16;
    uint snap = slot * SNAPSHOT_BYTES + at;
    RWByteAddressBuffer tile = ResourceDescriptorHeap[slot * 2];
    RWByteAddressBuffer mem = ResourceDescriptorHeap[slot * 2 + 1];
    uint4 mv = mem.Load4(at);
    if (entry & 16) {
        tile.Store4(at, mv);
        snapshots.Store4(snap, mv);
        return;
    }
    uint4 s = snapshots.Load4(snap);
    uint4 tv = tile.Load4(at);
    [unroll] for (uint k = 0; k < 4; k++) {
        if (mv[k] != s[k]) {
            tile.Store(at + k * 4, mv[k]);
            snapshots.Store(snap + k * 4, mv[k]);
        } else if (tv[k] != s[k]) {
            mem.Store(at + k * 4, tv[k]);
            snapshots.Store(snap + k * 4, tv[k]);
        }
    }
}

[RootSignature(MARK_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_mark(uint3 id : SV_DispatchThreadID) {
    // Each aligned 128-byte span lies in one page and one summary part. Claim its written
    // dwords with one OR instead of contending on the same pair of atomics up to 32 times.
    uint first = p.a & 127;
    uint last = first + p.c - 1;
    if (id.x > (last >> 7))
        return;
    uint lo = (p.a & ~127u) + (id.x << 7);
    uint hi = p.b + (lo < (p.a & ~127u) ? 1u : 0u);
    uint granule = hi < 256 ? ((hi << 1) | (lo >> 31)) : 512;
    uint block = eager.Load(EAGER_GRANULES + granule * 4);
    uint entry = eager.Load(EAGER_BLOCKS + block * EAGER_BLOCK_BYTES + ((lo >> 14) & 0x1FFFC));
    if (entry == 0)
        return;
    uint slot = entry - 1;
    uint in_page = lo & 0xFFFF;
    uint bits = id.x == 0 ? 0xFFFFFFFFu << (first >> 2) : 0xFFFFFFFFu;
    if (id.x == (last >> 7))
        bits &= 0xFFFFFFFFu >> (31 - ((last >> 2) & 31));
    eager.InterlockedOr(EAGER_BITS + slot * EAGER_SLOT_BITS + (in_page >> 7) * 4, bits);
    eager.InterlockedOr(EAGER_SUMMARY + slot * 4, 1u << (in_page >> 12));
}
