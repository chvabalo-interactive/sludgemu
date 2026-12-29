#pragma once

#include "hle/hle.h"

// Host-function override tables, merged by hle_find_host_override().

extern const HleExport g_module_overrides[];
extern const u32 g_module_override_count;

extern const HleExport g_window_overrides[];
extern const u32 g_window_override_count;

extern const HleExport g_memory_overrides[];
extern const u32 g_memory_override_count;

// Sets aside the address space NtEnable32BitProcess gives the title, before anything else is put there.
bool reserve_32bit_space();

extern const HleExport g_file_overrides[];
extern const u32 g_file_override_count;

extern const HleExport g_copy_overrides[];
extern const u32 g_copy_override_count;

extern const HleExport g_registry_overrides[];
extern const u32 g_registry_override_count;
extern const HleExport g_media_overrides[];
extern const u32 g_media_override_count;

extern const HleExport g_audio_overrides[];
extern const u32 g_audio_override_count;

// WinHTTP, for titles' Xbox Live requests (xgameruntime/live_http.cpp).
extern const HleExport g_live_overrides[];
extern const u32 g_live_override_count;

extern const HleExport g_cpu_overrides[];
extern const u32 g_cpu_override_count;
void cpu_overrides_init();
// Has this process park threads (core/thread_parking.h) once `process`, a program the title starts, asks for
// its threads to starve others.
void watch_starvation(DWORD process);

// Host runtime interoperability: functions the host VC++ runtime (loaded from System32) must call
// through us because they act on title images the native loader never mapped. Applied to host
// modules' IATs, not just to title imports, so they must forward anything they don't handle.
extern const HleExport g_host_runtime_overrides[];
extern const u32 g_host_runtime_override_count;
void module_overrides_init();
