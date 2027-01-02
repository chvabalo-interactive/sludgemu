#pragma once

#include <windows.h>

#include "common/array.h"
#include "common/types.h"

// What we know about the title being launched, mostly from its MicrosoftGame.Config.
struct TitleInfo {
    wchar_t dir[MAX_PATH];         // package root
    wchar_t exe_path[MAX_PATH];    // full path to the executable
    wchar_t display_name[256];      // window caption
    // Guest declarations only. Never register these as the Windows host or use as OAuth credentials.
    char title_id[9];               // eight uppercase hexadecimal digits, empty if unknown
    char msa_app_id[256];
    char package_name[51];
    char package_publisher[4096];   // Identity Publisher distinguished name, not the display label
    char resource_id[31];
    char application_id[65];        // selected Executable Id
    char store_id[32];              // Microsoft Store product id, e.g. "9NL3WWNZLZZN"
    char description[256];          // ShellVisuals Description
    char publisher_display_name[128]; // ShellVisuals PublisherDisplayName
    u16 version_major;              // Identity Version A.B.C.D
    u16 version_minor;
    u16 version_build;
    u16 version_revision;
    u64 pls_quota; // persistent local storage size in bytes (0 if none declared)
    bool xbox_one; // built for the Xbox One family (default Xbox Series)
    bool kernelx;  // ... for its first system layer (kernelx.dll, Direct3D 11)
    bool fission;  // runs an earlier console's title: gets a 32-bit address space for it
    bool advanced_memory_one_x;
    bool advanced_memory_series_x; // title memory mode "Advanced" (default Standard)
    bool advanced_memory_series_s;
};

// The title being run (filled in by main before anything else starts).
extern TitleInfo g_title;

// `path` may be the package directory (executable picked from MicrosoftGame.Config) or the
// executable itself.
bool title_resolve(const wchar_t* path, TitleInfo* out, wchar_t* error, usize error_cap);

// The title's add-on packages (downloadable content), set at startup and constant from then on: folders in
// the title's or beside it whose MicrosoftGame.Config has a StoreId and names the title as its base. Their
// executable fields are empty.
extern Array<TitleInfo> g_add_ons;
void title_find_add_ons();

// The add-on with this store id, which is also its package identifier. nullptr: not installed.
const TitleInfo* title_add_on(const char* store_id);

// Host directory for per-title user data (%LOCALAPPDATA%\sludgemu\<title id>\<name>), created on
// demand. Written with a trailing backslash. Returns false if it can't be created.
bool title_data_dir(const wchar_t* name, wchar_t* out, usize cap);
