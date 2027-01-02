#pragma once

#include "common/types.h"

struct TitleInfo;

// Console file-system paths as seen by the title, mapped to host paths.
//
// On console the title's package is mounted at G:\, its temporary storage at T:\, its persistent local
// storage at P:\ and a development build's scratch drive at D:\; the last three are kept in the title's
// data folder here. Each add-on package is a folder of G:\ named by its store id, wherever it is on the
// host. Everything else a title touches comes from runtime APIs (save data, ...) which hand
// out host paths directly. Separators are normalized and repeated separators collapsed, since titles build
// paths like "G://settings/".

// Writes the host path for `path` to `out`. Paths that are not console paths are copied
// unchanged. Returns false if the result doesn't fit.
bool vfs_translate(const wchar_t* path, wchar_t* out, usize cap);

// Where the title sees an add-on package; no separator at the end.
void vfs_add_on_path(const TitleInfo& add_on, char* out, usize cap);
