// Static samplers created in the same order in every process that makes pipelines.
//
// Why: desktop drivers put each distinct static sampler a process creates into a table of their own, in
// the order the process first creates them, and compile the sampler's place in that table into the
// pipeline. So the same pipeline (same shader, same root signature) compiles differently in two processes
// that created other static samplers before it in a different order: a pipeline the pipeline warm-up's
// helper processes (gpu/pipeline_warmup.h) keep in the pipeline store (gpu/pipeline_store.h) would name
// the wrong samplers in the title's process, unless the driver noticed and refused it.
// Measured on NVIDIA: the cached blob of one compute pipeline differs by some 400 bytes of code between
// processes that created 0, 5 or 12 other static samplers first, and is the same in processes that create
// the same samplers in the same order first, whatever they create after them.
//
// So every distinct static sampler description met is kept in a list file in the shader cache root, in
// the order first met. At device creation the title's process and every helper create all listed samplers
// in that order, each in a small root signature kept for the whole process, before anything else creates
// root signatures; the layer's own samplers are registered first. A sampler found later is appended to the
// file (one process at a time, under a file lock) and created at once. Only the title's process appends:
// helpers only read the list, which the warm-up completes with the samplers of the pipeline book's root
// signatures before it starts them.

#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/array.h"
#include "common/types.h"

// A static sampler's description without its register, space or root signature: what the driver's table
// keys by (the visibility too, to be safe: a description listed twice only costs a duplicate).
struct SamplerRecord {
    u32 filter;
    u32 address[3];
    u32 mip_bias; // f32 bits
    u32 max_anisotropy;
    u32 comparison;
    u32 border_color;
    u32 min_lod; // f32 bits
    u32 max_lod; // f32 bits
    u32 visibility;
    u32 flags;
};

static_assert(sizeof(SamplerRecord) == 48, "sampler record layout");

// --- the pure parts (unit tested) ---

void sampler_record_from_desc(const D3D12_STATIC_SAMPLER_DESC1& desc, SamplerRecord* out);
// The description for `record` at register `shader_register` of space 0.
void sampler_record_to_desc(const SamplerRecord& record, u32 shader_register,
                            D3D12_STATIC_SAMPLER_DESC1* out);
bool sampler_record_equal(const SamplerRecord& a, const SamplerRecord& b);

// The file: a header, then one checked entry per record. Sizes for writing:
#define SAMPLER_FILE_HEADER_BYTES 16
#define SAMPLER_FILE_ENTRY_BYTES  52
void sampler_file_header(u8* out);
void sampler_file_entry(const SamplerRecord& record, u8* out);
// Reads the records of a file's contents into `out` (appended), up to a damaged or torn entry. False if the
// header isn't ours (an empty file has none and is fine: true, no records).
bool sampler_file_parse(const u8* data, usize size, Array<SamplerRecord>* out);

// Merging with what another process appended meanwhile: `known` is this process's list (in creation
// order), `file` the file's, `found` samplers this process just met. `adopt` gets the file's records this
// process doesn't know (file order): they are created first, as in the processes that appended them;
// `append` gets what the file lacks: this process's records, then the new ones found (each once).
void sampler_list_merge(const SamplerRecord* known, u32 known_count, const SamplerRecord* file,
                        u32 file_count, const SamplerRecord* found, u32 found_count,
                        Array<SamplerRecord>* adopt, Array<SamplerRecord>* append);

u64 sampler_list_digest(const SamplerRecord* records, u32 count);

// --- the process's list ---

// Reads the list in `cache_root` and creates its samplers on `device`, in order. `may_append`: this
// process adds the samplers it meets to the file (the title's); otherwise it only reads it (helpers).
// Without a list file nothing is created; a list that can't be read is logged and ignored.
void static_samplers_open(ID3D12Device* device, const wchar_t* cache_root, bool may_append);
// Releases all kept sampler root signatures on the previous device and, when `device` is non-null,
// recreates every listed sampler in order on the new device (for gpu_reopen_device after warm-up).
void static_samplers_rebind(ID3D12Device* device);

// Samplers about to be created in a root signature: those not listed yet are listed and created first, in
// order. Thread safe; cheap once all are known (a lookup per sampler).
void static_samplers_note(const D3D12_STATIC_SAMPLER_DESC1* samplers, u32 count);
// The same for the static samplers of a serialized root signature (or shader bytecode holding one).
void static_samplers_note_signature(const void* blob, usize size);

// The digest of the list as this process created it (0 while nothing is listed).
u64 static_samplers_digest();
