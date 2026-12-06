#pragma once

#include "hle/d3d12/d3d12_objects.h"

// Render target, depth and UAV textures share video memory where their title memory is the same.
//
// Such a texture's desktop texture is reserved and its tiles are those of the title memory under it, for
// its class (gpu/shared_tiles.h, gpu/tile_classes.h): its tile i belongs to the page i * 64 KiB into its
// memory. Textures of the same description from the same place (one class) share every tile, and so their
// texels, as on console: a texture made again over its memory finds what it held. Textures of other
// classes over the same memory don't share tiles: desktop drivers lay out each description's texels in
// their own way, so one's bytes are garbage to another, and larp gives every title texture memory of its
// own. (Console titles reuse render target memory across passes with textures of other descriptions;
// what passes between them goes through views, hle/d3d12/placed_targets.h.) Tiles past the title memory's
// last whole page (desktop layouts can be larger) and tiles of pages without memory are the texture's
// own.
//
// Tiles follow the title's mappings: a mapping change under a texture remaps its tiles before the GPU
// next runs title work. Mapping runs on the tile queue (gpu_tile_queue), which title submissions wait for
// (gpu_queue_follow_tiles).
//
// Desktop render target and depth textures need their compression metadata initialized (a clear, copy
// or discard) before first use; console titles may draw into new targets without one. A new texture's
// subresources whose tiles hold no contents yet (fresh from the pool) are discarded on that queue right
// after their tiles are mapped, and every fresh tile of a new texture (render target, depth or UAV) gets
// zeros: on console, memory never written reads zero, and titles read new targets before writing them
// all (a discard keeps what the tile's last texture left). Subresources sharing tiles with a texture
// of their class keep them: on console that memory holds what the other texture left there.
//
// SLUDGE_TARGET_TILES=0 turns this off (whole desktop textures, as before), for comparisons.

void target_tiles_init();

// Whether a console resource's desktop texture shares tiles this way, by its description and memory
// (whether desktop D3D12 makes reserved textures of its kind is the caller's to check).
bool target_tiles_eligible(const ConsoleResource* r);

// Registers `texture`, a reserved texture just created for `r` from the desktop description `desc` in
// `layout`; its tiles are mapped before the next title submission. Takes a reference of its own. False
// (logged) if its tiles can't be followed: the caller makes a whole texture instead.
bool target_tiles_add(ConsoleResource* r, ID3D12Resource* texture, const D3D12_RESOURCE_DESC1& desc,
                      D3D12_BARRIER_LAYOUT layout);

// Before the resource is destroyed: its tiles go back (once the GPU is done with them).
void target_tiles_remove(ConsoleResource* r);

// Before a title submission: maps the tiles of textures made or remapped since the last one, and unmaps
// those of removed textures, on the tile queue. The submission waits for that by itself (its queue follows
// the tile queue, see gpu_queue_follow_tiles).
void target_tiles_submit();

// --- activation --------------------------------------------------------------------------------------
//
// Titles reuse render target memory across passes with textures of other descriptions, which take turns
// writing it while all of them stay alive. Desktop render target and depth textures keep compression
// metadata in their tiles, which is the last writer's: a texture writing tiles a texture of another
// description (another class, see gpu/tile_classes.h) wrote last must be activated first (a discard),
// or it writes through the other's metadata and shows blocks of garbage. A texture whose own class
// still owns its tiles keeps its contents (others may have read them meanwhile), as on console.
//
// Who wrote a tile last is known only in GPU order, so command lists note their writes of such textures
// as they record (TargetWrite) and the queue decides at submission: a list splits before the first write
// of each texture whose tiles are shared with another class (TargetWrite::boundary), and the queue runs
// an activation list between the two parts where the tiles' owner is another class
// (list_targets_prelude). After each part, its writes own their tiles (target_tiles_written). A texture
// written again in the same list after another class wrote its tiles there is activated right in the
// list (known from the recording order). Reads never activate. Only render target and depth textures
// take part (UAV-only textures keep no such metadata).

// TargetRange, TargetWriteKind and TargetWrite: see target_writes.h.

// The id of a resource's target texture (registered by target_tiles_add), or 0. Ids aren't reused: a
// removed texture's id names nothing. Call while the title holds the resource.
u32 target_tiles_id(const ConsoleResource* r);

struct TargetInfo {
    bool writer;  // a render target or depth texture: its writes are noted
    bool aliased; // its tiles are shared with another class, or may be (not known yet)
};
// What a command list recording needs of target texture `id`. False if `id` names no live texture. Never
// waits for the lock: while it is busy the texture counts as an aliased writer.
bool target_tiles_info(u32 id, TargetInfo* out);

// Whether writes of `a`'s range and `b`'s range touch the same tiles from textures of different classes.
bool target_tiles_overlap(u32 a, const TargetRange& ra, u32 b, const TargetRange& rb);

// Activation barriers for a write of `w.range` of texture `w.target`, written to `out` (at most `max`):
// with `foreign_only`, only for the subresources whose tiles another class owns (in submission order, so
// far); else for every subresource written. Returns how many; while that is `max`, call again for more
// with the same `*next` (0 at first: where the walk over the range goes on).
u32 target_tiles_activation(const TargetWrite& w, bool foreign_only, u32* next, D3D12_TEXTURE_BARRIER* out,
                            u32 max);

// The writes went to the queue, in this order: their tiles are their classes' now.
void target_tiles_written(const TargetWrite* writes, u32 count);

// Counters for the periodic report (writes activated, by where): in the list, where another class wrote
// the texture's tiles before in the same list; in the list where it couldn't split (decided at recording);
// by the queue before a part. Also list splits for first writes, and first writes the queue found needed
// no activation.
enum TargetCounter : u32 {
    TARGET_COUNT_IN_LIST,
    TARGET_COUNT_AT_RECORDING,
    TARGET_COUNT_SPLITS,
    TARGET_COUNT_PRELUDES,
    TARGET_COUNT_UNNEEDED,
    TARGET_COUNT_KINDS,
};
void target_tiles_count(TargetCounter counter, u32 n);

struct TargetTileUsage {
    u32 textures;
    u64 shared;     // bytes of tiles named by title memory, each counted once
    u64 own;        // bytes of tiles of one texture's own
    u64 referenced; // bytes the same tiles would take as textures of their own
};
void target_tiles_usage(TargetTileUsage* out);
