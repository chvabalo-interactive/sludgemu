// The console programs titles created, kept on disk across shader cache generations: what translating a
// program takes (its console code and what the translator is told about it, ShaderInfo), by its key.
//
// The shader cache keeps translated programs per generation (gpu/shader_cache.h), and every translator
// build is a generation of its own, which starts with an empty cache. The pipeline book carries over to
// a new generation (gpu/pipeline_book.h), but the warm-up can make a pipeline only from its program's
// DXIL, and the DXIL of a new generation can only come from translating the program again: the code
// store holds what that takes, so the warm-up translates before the title starts what the title would
// otherwise wait for while it runs (gpu/pipeline_warmup.h).
//
// One file per program and ShaderInfo layout (shader_cache\code\<key>.<tag>.code, the tag naming the
// entry format and the ShaderInfo layout): a header (magic, format, key, the ShaderInfo layout, sizes, a
// checksum), the ShaderInfo bytes, the code. Builds of another layout keep entries of their own beside
// these and never read, replace or delete them. Written whole under a temporary name, then renamed into
// place, replacing what is there (a file found damaged; two processes writing the same program write the
// same bytes). Programs of every stage can be kept: ShaderInfo holds every stage's fields (a pixel
// program's interpolation and export formats, a vertex program's input layout, a mesh program's limits),
// which is all translation takes besides the code, so a program comes out of the store with the key it
// went in with. Which programs are kept is the shader workers' choice (gpu/shader_programs.cpp).
//
// Aging: an entry's last write time is refreshed (at most daily) while titles create its program, and
// entries unused for a month are pruned - a month before the store's most recent use, not before now, so
// that a run after a long break (likely a new translator build: the moment the store is for) finds it
// whole. The store is listed once when opened (which programs it has, which are due a refresh), so that
// programs already kept cost no disk access.
//
// ShaderInfo records contain the fixed prefix followed by root ranges, native layout and native
// use records. The layout tag excludes incompatible entries. No host addresses are persisted.
//
// Two processes at once: entries are written whole and renamed (readers see a whole entry or none);
// deletions happen only to entries that are damaged or past their age, and a reader that loses one to
// the other process misses it (the title translates the program when it creates it).

#pragma once

#include "common/types.h"
#include "shader/translate.h"

#define CODE_STORE_HEADER_BYTES 40
#define CODE_STORE_MAX_CODE     (16u << 20) // console programs are far smaller; a larger one is damage

usize shader_info_bytes(const ShaderInfo& info);
usize shader_info_tail_bytes(const ShaderInfo& info);
// Copy all borrowed spans to the supplied storage and point info at that copy.
void shader_info_copy_tail(ShaderInfo* info, u8* out);
void shader_info_encode(const ShaderInfo& info, u8* out);
// As with code_entry_decode, returned spans borrow the aligned input bytes.
bool shader_info_decode(const u8* data, usize size, ShaderInfo* info);

// The ShaderInfo layout this build reads and writes (see above).
u64 code_store_info_layout();
// The tag in this build's entry names: the entry format and the ShaderInfo layout.
u64 code_store_tag();

// The key and tag a file name spells ("<key>.<tag>.code", 16 hex digits each), or false.
bool code_entry_parse_name(const wchar_t* name, u64* key, u64* tag);
// Entries last written before this are past `max_age_days` (FILETIME units): counted back from the
// store's most recent use (`newest`, the latest entry's last write time), not from now.
u64 code_store_cutoff(u64 newest, u32 max_age_days);

// --- entries ---

usize code_entry_bytes(const ShaderInfo& info, u32 code_size);
// Writes the entry of program `key` to `out` (code_entry_bytes(info, code_size) bytes); returns its size.
usize code_entry_encode(u64 key, const void* code, u32 code_size, const ShaderInfo& info, u8* out);
// Checks `data` as the entry of program `key`: false unless it is whole, of this format and ShaderInfo
// layout, and its checksum matches. On success `*code` points into `data`.
bool code_entry_decode(const u8* data, usize size, u64 key, const u8** code, u32* code_size,
                       ShaderInfo* info);

// --- files ---
//
// Every call does nothing (misses) while the store isn't open. Calls access the disk: callers keep them
// off threads titles wait for.

// Uses (and creates) `root`\code\ (`root` with a trailing backslash), and lists the entries of this
// build not past `max_age_days`. False if the folder can't be made or listed.
bool code_store_open(const wchar_t* root, u32 max_age_days);
void code_store_close();

enum CodeStoreKnown : u32 {
    CODE_UNKNOWN,     // not kept (when the store was opened)
    CODE_KNOWN,       // kept, and used recently
    CODE_KNOWN_STALE, // kept, and due a refresh of its last write time (code_store_touch)
};
// What the listing made at code_store_open says of program `key`: no disk access, any thread.
CodeStoreKnown code_store_known(u64 key);
// Whether the store has program `key` (code_store_known says so).
bool code_store_has(u64 key);

enum CodeStorePut : u32 {
    CODE_PUT_WRITTEN,
    CODE_PUT_PRESENT, // there already (its use noted)
    CODE_PUT_FAILED,  // not written (disk full, no access); GetLastError tells
};

// Keeps program `key` unless it is kept already (then refreshes its last write time when due).
CodeStorePut code_store_put(u64 key, const void* code, u32 code_size, const ShaderInfo& info);
// Refreshes the last write time of program `key`'s entry when due. False if it isn't kept.
bool code_store_touch(u64 key);
// Program `key`: its code (malloc'ed) and info. False if it isn't kept, or its entry doesn't check out
// (then it is damaged, and removed: kept again when a title next creates the program).
bool code_store_get(u64 key, u8** code, u32* code_size, ShaderInfo* info);
// Deletes entries (of any layout) past `max_age_days` (see code_store_cutoff), and temporary files left
// by interrupted writes. Returns the number of entries removed.
u32 code_store_prune(u32 max_age_days);
