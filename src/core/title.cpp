#include "core/title.h"

#include <stdio.h>
#include <stdlib.h>

#include "common/log.h"
#include "common/str.h"
#include "loader/pe_image.h"

#include <shlwapi.h>
#include <wrl/client.h>
#include <xmllite.h>

using Microsoft::WRL::ComPtr;

// Never accept a truncated identity. XmlLite handles encoding, entities and comments.
template <usize N> static bool attribute(IXmlReader* reader, const wchar_t* name, char (&out)[N]) {
    if (reader->MoveToAttributeByName(name, nullptr) != S_OK)
        return true;
    const wchar_t* value = nullptr;
    bool ok = SUCCEEDED(reader->GetValue(&value, nullptr)) &&
              WideCharToMultiByte(CP_UTF8, 0, value, -1, out, (int)N, nullptr, nullptr) > 0;
    reader->MoveToElement();
    return ok;
}

// Consume a scalar up to its closing tag. Do not treat nested elements as declarations.
template <usize N> static bool scalar(IXmlReader* reader, char (&out)[N]) {
    if (reader->IsEmptyElement())
        return true;
    XmlNodeType type;
    usize used = 0;
    while (reader->Read(&type) == S_OK) {
        if (type == XmlNodeType_EndElement) {
            usize start = strspn(out, " \t\r\n");
            while (used > start && strchr(" \t\r\n", out[used - 1]))
                --used;
            memmove(out, out + start, used - start);
            out[used - start] = 0;
            return true;
        }
        if (type == XmlNodeType_Element)
            return false;
        if (type == XmlNodeType_Text || type == XmlNodeType_CDATA) {
            const wchar_t* value = nullptr;
            if (FAILED(reader->GetValue(&value, nullptr)))
                return false;
            int n = WideCharToMultiByte(CP_UTF8, 0, value, -1, out + used, (int)(N - used), nullptr, nullptr);
            if (!n)
                return false;
            used += n - 1;
        }
    }
    return false;
}

// Localized packages name strings in their resources.pri: replaces such a reference with its text in the
// host's language, or with nothing if it can't be read. A bare name is in the package's "resources" map.
template <usize N> static void load_resource(const wchar_t* dir, char (&text)[N]) {
    const char* prefix = "ms-resource:";
    if (strncmp(text, prefix, strlen(prefix)))
        return;
    const char* name = text + strlen(prefix);
    const char* root = !strncmp(name, "//", 2) ? "ms-resource:"
                       : name[0] == '/'        ? "ms-resource://"
                       : strchr(name, '/')     ? "ms-resource:///"
                                               : "ms-resource:///resources/";
    wchar_t source[MAX_PATH + N + 64];
    wchar_t value[N] = {};
    _snwprintf(source, ARRAY_COUNT(source), L"@{%s\\resources.pri? %S%S}", dir, root, name);
    HRESULT hr = SHLoadIndirectString(source, value, (UINT)N, nullptr);
    if (FAILED(hr) || !str_to_narrow(text, N, value)) {
        LOG_W("title", "cannot read %s from the package's resources (0x%08lx)", name, (unsigned long)hr);
        text[0] = 0;
    }
}

static bool read_identity(IXmlReader* xml, TitleInfo* out) {
    char version[32] = {};
    if (!attribute(xml, L"Name", out->package_name) ||
        !attribute(xml, L"Publisher", out->package_publisher) ||
        !attribute(xml, L"ResourceId", out->resource_id) || !attribute(xml, L"Version", version))
        return false;
    unsigned a = 1, b = 0, c = 0, d = 0;
    char extra;
    if (version[0] &&
        (sscanf(version, "%5u.%5u.%5u.%5u%c", &a, &b, &c, &d, &extra) != 4 || (a | b | c | d) > 65535))
        return false;
    out->version_major = (u16)a;
    out->version_minor = (u16)b;
    out->version_build = (u16)c;
    out->version_revision = (u16)d;
    return true;
}

// `base`: with an add-on's config, the title to look for among those it is for; `for_base` tells if it's
// there.
static bool read_config(IStream* file, TitleInfo* out, const wchar_t* selected,
                        const TitleInfo* base = nullptr, bool* for_base = nullptr) {
    STATSTG stat = {};
    ComPtr<IXmlReader> xml;
    if (FAILED(file->Stat(&stat, STATFLAG_NONAME)) || stat.cbSize.QuadPart >= MiB(4) ||
        FAILED(CreateXmlReader(IID_PPV_ARGS(&xml), nullptr)) ||
        FAILED(xml->SetProperty(XmlReaderProperty_DtdProcessing, DtdProcessing_Prohibit)) ||
        FAILED(xml->SetInput(file)))
        return false;

    char display[1024] = {}, override_name[1024] = {};
    bool identity = false, title = false, msa = false, store = false;
    enum { Other, Executables, Storage, Machine, Products, Registration } parent = Other;
    XmlNodeType type;
    HRESULT hr;
    while ((hr = xml->Read(&type)) == S_OK) {
        if (type != XmlNodeType_Element)
            continue;
        const wchar_t* name = nullptr;
        UINT depth;
        if (FAILED(xml->GetDepth(&depth)) || FAILED(xml->GetLocalName(&name, nullptr)))
            return false;
        if (depth == 0 && wcscmp(name, L"Game"))
            return false;
        const wchar_t* ns = nullptr;
        if (FAILED(xml->GetNamespaceUri(&ns, nullptr)))
            return false;
        if (ns && *ns) {
            if (depth == 1)
                parent = Other;
            continue;
        }
        if (depth == 1) {
            parent = Other;
            if (!wcscmp(name, L"Identity")) {
                if (identity || !read_identity(xml.Get(), out))
                    return false;
                identity = true;
            } else if (!wcscmp(name, L"TitleId")) {
                char id[64] = {};
                if (title || !scalar(xml.Get(), id))
                    return false;
                title = true;
                if (strlen(id) == 8 && strspn(id, "0123456789abcdefABCDEF") == 8)
                    snprintf(out->title_id, sizeof(out->title_id), "%08X", (unsigned)strtoul(id, nullptr, 16));
                else if (id[0])
                    return false;
            } else if (!wcscmp(name, L"MSAAppId")) {
                if (msa || !scalar(xml.Get(), out->msa_app_id))
                    return false;
                msa = true;
            } else if (!wcscmp(name, L"StoreId")) {
                if (store || !scalar(xml.Get(), out->store_id))
                    return false;
                store = true;
            } else if (!wcscmp(name, L"ShellVisuals")) {
                attribute(xml.Get(), L"DefaultDisplayName", display);
                attribute(xml.Get(), L"Description", out->description);
                attribute(xml.Get(), L"PublisherDisplayName", out->publisher_display_name);
            } else if (!wcscmp(name, L"ExecutableList")) {
                parent = Executables;
            } else if (!wcscmp(name, L"PersistentLocalStorage")) {
                parent = Storage;
            } else if (!wcscmp(name, L"VirtualMachine")) {
                parent = Machine;
            } else if (!wcscmp(name, L"AllowedProducts")) {
                parent = Products;
            } else if (!wcscmp(name, L"DesktopRegistration")) {
                parent = Registration;
            }
        }
        if (depth == 2 && parent == Executables && !wcscmp(name, L"Executable") && !out->exe_path[0]) {
            char exe[4 * MAX_PATH] = {};
            wchar_t path[MAX_PATH];
            if (!attribute(xml.Get(), L"Name", exe) || !str_to_wide(path, MAX_PATH, exe))
                return false;
            if (selected && _wcsicmp(selected, path))
                continue;
            int n = _snwprintf(out->exe_path, MAX_PATH, L"%s\\%s", out->dir, path);
            if (n < 0 || n >= MAX_PATH || !attribute(xml.Get(), L"Id", out->application_id))
                return false;
            attribute(xml.Get(), L"OverrideDisplayName", override_name);
            char family[32] = {};
            if (!attribute(xml.Get(), L"TargetDeviceFamily", family))
                return false;
            out->xbox_one = !_stricmp(family, "XboxOne");
        } else if (depth == 2 && parent == Storage && !wcscmp(name, L"SizeMB")) {
            char size[32] = {};
            if (!scalar(xml.Get(), size))
                return false;
            out->pls_quota = strtoull(size, nullptr, 10) << 20;
        } else if (depth == 2 && parent == Machine &&
                   (!wcscmp(name, L"XboxAnacondaTitleMemory") || !wcscmp(name, L"XboxLockhartTitleMemory") ||
                    !wcscmp(name, L"XboxOneXTitleMemory"))) {
            bool& advanced = !wcscmp(name, L"XboxAnacondaTitleMemory")   ? out->advanced_memory_series_x
                             : !wcscmp(name, L"XboxLockhartTitleMemory") ? out->advanced_memory_series_s
                                                                         : out->advanced_memory_one_x;
            char mode[32] = {};
            if (!scalar(xml.Get(), mode))
                return false;
            advanced = !_stricmp(mode, "Advanced");
        } else if (depth == 2 && base && parent == Products && !wcscmp(name, L"AllowedProduct")) {
            char id[sizeof(base->store_id)] = {};
            if (!scalar(xml.Get(), id))
                return false;
            *for_base |= id[0] && !_stricmp(id, base->store_id);
        } else if (depth == 2 && base && parent == Registration && !wcscmp(name, L"MainPackageDependency")) {
            // Names the package instead: all there is for titles from before store ids.
            char package[sizeof(base->package_name)] = {};
            if (!attribute(xml.Get(), L"Name", package))
                return false;
            *for_base |= package[0] && !_stricmp(package, base->package_name);
        }
    }
    char (&name)[sizeof(display)] = override_name[0] ? override_name : display;
    load_resource(out->dir, name);
    load_resource(out->dir, out->description);
    load_resource(out->dir, out->publisher_display_name);
    str_to_wide(out->display_name, ARRAY_COUNT(out->display_name), name);
    return hr == S_FALSE;
}

// What an AppxManifest.xml says of the title, for those from before MicrosoftGame.Config. It may be missing.
static void read_manifest(TitleInfo* out) {
    wchar_t path[MAX_PATH];
    ComPtr<IStream> file;
    ComPtr<IXmlReader> xml;
    if (_snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\AppxManifest.xml", out->dir) < 0 ||
        FAILED(SHCreateStreamOnFileEx(path, STGM_READ | STGM_SHARE_DENY_WRITE, 0, FALSE, nullptr, &file)) ||
        FAILED(CreateXmlReader(IID_PPV_ARGS(&xml), nullptr)) ||
        FAILED(xml->SetProperty(XmlReaderProperty_DtdProcessing, DtdProcessing_Prohibit)) ||
        FAILED(xml->SetInput(file.Get())))
        return;
    char display[1024] = {};
    XmlNodeType type;
    while (xml->Read(&type) == S_OK) {
        const wchar_t* name = nullptr;
        if (type != XmlNodeType_Element || FAILED(xml->GetLocalName(&name, nullptr)))
            continue;
        char fission[8] = {};
        if (!wcscmp(name, L"Identity") && !read_identity(xml.Get(), out))
            LOG_W("title", "the package manifest's identity isn't valid");
        else if (!wcscmp(name, L"XboxFission") && attribute(xml.Get(), L"IsFissionApp", fission))
            out->fission = !strcmp(fission, "true");
        else if (!wcscmp(name, L"DisplayName") && !scalar(xml.Get(), display))
            LOG_W("title", "the package manifest's display name isn't valid");
    }
    load_resource(out->dir, display);
    str_to_wide(out->display_name, ARRAY_COUNT(out->display_name), display);
}

static void set_error(wchar_t* error, usize cap, const wchar_t* fmt, const wchar_t* arg) {
    if (error && cap) {
        _snwprintf(error, cap, fmt, arg);
        error[cap - 1] = 0;
    }
}

TitleInfo g_title;

bool title_resolve(const wchar_t* path, TitleInfo* out, wchar_t* error, usize error_cap) {
    memset(out, 0, sizeof(*out));

    wchar_t full[MAX_PATH];
    DWORD length = GetFullPathNameW(path, MAX_PATH, full, nullptr);
    if (!length || length >= MAX_PATH) {
        set_error(error, error_cap, L"Invalid path: %s", path);
        return false;
    }
    usize len = wcslen(full);
    while (len > 3 && (full[len - 1] == L'\\' || full[len - 1] == L'/'))
        full[--len] = 0;

    DWORD attr = GetFileAttributesW(full);
    if (attr == INVALID_FILE_ATTRIBUTES) {
        set_error(error, error_cap, L"Path does not exist:\n%s", full);
        return false;
    }
    bool is_dir = (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if (is_dir)
        str_copy_w(out->dir, MAX_PATH, full);
    else
        path_dir_w(out->dir, MAX_PATH, full);

    wchar_t config_path[MAX_PATH];
    int n = _snwprintf(config_path, MAX_PATH, L"%s\\MicrosoftGame.Config", out->dir);
    if (n < 0 || n >= MAX_PATH) {
        set_error(error, error_cap, L"Package path too long:\n%s", out->dir);
        return false;
    }
    ComPtr<IStream> file;
    HRESULT hr = SHCreateStreamOnFileEx(config_path, STGM_READ | STGM_SHARE_DENY_WRITE, 0, FALSE, nullptr, &file);
    if (SUCCEEDED(hr)) {
        if (!read_config(file.Get(), out, is_dir ? nullptr : path_file_name_w(full))) {
            set_error(error, error_cap, L"Invalid MicrosoftGame.Config:\n%s", config_path);
            return false;
        }
    } else if (hr != HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND) && hr != STG_E_FILENOTFOUND) {
        set_error(error, error_cap, L"Cannot read MicrosoftGame.Config:\n%s", config_path);
        return false;
    } else {
        LOG_W("title", "no MicrosoftGame.Config in package directory");
    }
    if (!is_dir)
        str_copy_w(out->exe_path, MAX_PATH, full);
    if (!out->exe_path[0]) {
        set_error(error, error_cap, L"No executable listed in MicrosoftGame.Config in:\n%s", out->dir);
        return false;
    }
    if (GetFileAttributesW(out->exe_path) == INVALID_FILE_ATTRIBUTES) {
        set_error(error, error_cap, L"Title executable not found:\n%s", out->exe_path);
        return false;
    }

    // Titles from before MicrosoftGame.Config: only the Xbox One's first system layer has kernelx.dll.
    char imports[128][64];
    u32 import_count = 0;
    if (FAILED(hr) && pe_file_import_names(out->exe_path, imports, ARRAY_COUNT(imports), &import_count))
        for (u32 i = 0; i < import_count; i++)
            out->kernelx |= str_ieq(imports[i], "kernelx.dll");
    out->xbox_one |= out->kernelx;
    if (out->kernelx)
        read_manifest(out);

    if (!out->display_name[0])
        str_copy_w(out->display_name, ARRAY_COUNT(out->display_name), path_file_name_w(out->exe_path));
    return true;
}

Array<TitleInfo> g_add_ons;

const TitleInfo* title_add_on(const char* store_id) {
    for (u32 i = 0; i < g_add_ons.count; i++)
        if (!_stricmp(g_add_ons[i].store_id, store_id))
            return &g_add_ons[i];
    return nullptr;
}

static void find_add_ons_in(const wchar_t* dir) {
    wchar_t path[MAX_PATH];
    WIN32_FIND_DATAW entry;
    if (_snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\*", dir) < 0)
        return;
    HANDLE find = FindFirstFileW(path, &entry);
    if (find == INVALID_HANDLE_VALUE)
        return;
    do {
        if (!(entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !wcscmp(entry.cFileName, L".") ||
            !wcscmp(entry.cFileName, L".."))
            continue;
        TitleInfo info = {};
        ComPtr<IStream> file;
        if (_snwprintf_s(info.dir, MAX_PATH, _TRUNCATE, L"%s\\%s", dir, entry.cFileName) < 0 ||
            _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\MicrosoftGame.Config", info.dir) < 0 ||
            FAILED(SHCreateStreamOnFileEx(path, STGM_READ | STGM_SHARE_DENY_WRITE, 0, FALSE, nullptr, &file)))
            continue;
        bool for_title = false;
        if (!read_config(file.Get(), &info, nullptr, &g_title, &for_title) || !for_title ||
            !info.store_id[0]) {
            LOG_D("title", "not an add-on of this title: %ls", info.dir);
        } else if (title_add_on(info.store_id)) {
            LOG_D("title", "add-on %s is there twice, ignored: %ls", info.store_id, info.dir);
        } else {
            LOG_D("title", "add-on %s (%s %u.%u.%u.%u): %ls", info.store_id, info.package_name,
                  info.version_major, info.version_minor, info.version_build, info.version_revision,
                  info.dir);
            g_add_ons.push(info);
        }
    } while (FindNextFileW(find, &entry));
    FindClose(find);
}

void title_find_add_ons() {
    g_add_ons.clear();
    find_add_ons_in(g_title.dir);
    wchar_t parent[MAX_PATH];
    path_dir_w(parent, MAX_PATH, g_title.dir);
    find_add_ons_in(parent);
}

bool title_data_dir(const wchar_t* name, wchar_t* out, usize cap) {
    wchar_t base[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (!n || n >= MAX_PATH)
        return false;
    wchar_t title_id[16];
    str_to_wide(title_id, ARRAY_COUNT(title_id), g_title.title_id[0] ? g_title.title_id : "unknown");

    // Create each level; CreateDirectoryW fails harmlessly when it already exists.
    const wchar_t* levels[3] = {L"sludgemu", title_id, name};
    usize len = (usize)_snwprintf(out, cap, L"%s", base);
    for (u32 i = 0; i < 3; i++) {
        int written = _snwprintf(out + len, cap - len, L"\\%s", levels[i]);
        if (written < 0 || len + (usize)written + 2 > cap)
            return false;
        len += (usize)written;
        if (!CreateDirectoryW(out, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
            return false;
    }
    out[len++] = L'\\';
    out[len] = 0;
    return true;
}
