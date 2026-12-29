#include "core/title.h"
#include "core/vfs.h"
#include "hle/xmem/xmem_defs.h"
#include "hle/kernel/overrides.h"
#include "runtime_test.h"
#include "test.h"

extern const RuntimeApi g_runtime_api_XGame;
extern const RuntimeApi g_runtime_api_XPackage;

namespace {
struct Details {
    const char* package;
    u16 version[4];
    u32 kind;
    const char* display;
    const char* description;
    const char* publisher;
    const char* store;
    bool installing;
    u32 index, count;
    bool restricted;
    const char* title;
};

static bool CALLBACK inspect(void* context, const Details* d) {
    *(bool*)context = true;
    CHECK(!strcmp(d->title, "00ABCDEF"));
    CHECK(!strcmp(d->store, "TESTPRODUCT1"));
    CHECK(!strcmp(d->display, "Second & Final"));
    CHECK(!strcmp(d->publisher, "Studio"));
    CHECK(d->version[0] == 1 && d->version[1] == 2 && d->version[2] == 3 && d->version[3] == 65535);
    return false;
}

static bool put(const wchar_t* path, const char* content) {
    FILE* f = _wfopen(path, L"wb");
    if (!f)
        return false;
    bool ok = fputs(content, f) >= 0;
    return !fclose(f) && ok;
}
} // namespace

// The storage and scratch drives go to the title's data folder, but the host's own D: keeps the package's
// paths.
static void check_data_drives(const wchar_t* data_dir) {
    wchar_t previous[MAX_PATH] = L"", expected[MAX_PATH], out[MAX_PATH];
    GetEnvironmentVariableW(L"LOCALAPPDATA", previous, MAX_PATH);
    SetEnvironmentVariableW(L"LOCALAPPDATA", data_dir);
    wcscpy_s(g_title.dir, L"D:\\Games\\Title\\");
    strcpy_s(g_title.title_id, "00ABCDEF");
    swprintf_s(expected, L"%s\\sludgemu\\00ABCDEF\\scratch\\log.txt", data_dir);
    wchar_t stored[MAX_PATH];
    swprintf_s(stored, L"%s\\sludgemu\\00ABCDEF\\storage\\Users\\1", data_dir);
    CHECK(vfs_translate(L"P:/Users//1", out, MAX_PATH) && !_wcsicmp(out, stored));
    CHECK(vfs_translate(L"P:Users/./1", out, MAX_PATH) && !_wcsicmp(out, stored));
    CHECK(vfs_translate(L"P:/../Users/../Users/1", out, MAX_PATH) && !_wcsicmp(out, stored));
    CHECK(!vfs_translate(L"P:/Users/.. /1", out, MAX_PATH));
    auto create = host_override<decltype(&CreateFileW)>(g_file_overrides, g_file_override_count, "CreateFileW");
    auto move = host_override<decltype(&MoveFileW)>(g_file_overrides, g_file_override_count, "MoveFileW");
    auto replace = host_override<decltype(&ReplaceFileW)>(g_file_overrides, g_file_override_count, "ReplaceFileW");
    auto remove = host_override<decltype(&DeleteFileW)>(g_file_overrides, g_file_override_count, "DeleteFileW");
    using Rename = int(__cdecl*)(const char*, const char*);
    auto rename = host_override<Rename>(g_file_overrides, g_file_override_count, "rename");
    HMODULE crt = LoadLibraryW(L"ucrtbase.dll");
    CHECK(create && move && replace && remove && rename && crt);
    if (create && move && replace && remove && rename && crt) {
        HANDLE f = create(L"P:\\temp-world", GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
        CHECK(f != INVALID_HANDLE_VALUE);
        if (f != INVALID_HANDLE_VALUE)
            CloseHandle(f);
        CHECK(rename("P:/temp-world", "P:/world") == 0);
        CHECK(move(L"P:/world", L"P:/old-world"));
        f = create(L"P:/new-world", GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
        CHECK(f != INVALID_HANDLE_VALUE);
        if (f != INVALID_HANDLE_VALUE)
            CloseHandle(f);
        CHECK(replace(L"P:/old-world", L"P:/new-world", L"P:/backup-world", 0, nullptr, nullptr));
        f = create(L"P:/old-world", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        CHECK(f != INVALID_HANDLE_VALUE);
        if (f != INVALID_HANDLE_VALUE)
            CloseHandle(f);
        CHECK(remove(L"P:/old-world") && remove(L"P:/backup-world"));
    }
    if (crt)
        FreeLibrary(crt);
    g_title.xbox_one = false; // Xbox Series titles have no scratch drive
    CHECK(vfs_translate(L"d:/log.txt", out, MAX_PATH) && !wcscmp(out, L"d:/log.txt"));
    g_title.xbox_one = true;
    CHECK(vfs_translate(L"d:/log.txt", out, MAX_PATH) && !_wcsicmp(out, expected));
    const wchar_t* file = L"D:\\Games\\Title\\a.bin";
    CHECK(vfs_translate(file, out, MAX_PATH) && !wcscmp(out, file));
    CHECK(vfs_translate(L"d:/games/Title/a.bin", out, MAX_PATH) && !wcscmp(out, L"d:/games/Title/a.bin"));
    CHECK(vfs_translate(L"G:/a.bin", out, MAX_PATH) && !wcscmp(out, file));
    CHECK(vfs_translate(L"/a.bin", out, MAX_PATH) && !wcscmp(out, file));
    CHECK(vfs_translate(L"//a.bin", out, MAX_PATH) && !wcscmp(out, L"//a.bin")); // a server
    g_title.xbox_one = false;
    SetEnvironmentVariableW(L"LOCALAPPDATA", previous[0] ? previous : nullptr);
    const wchar_t* levels[] = {L"\\sludgemu\\00ABCDEF\\scratch", L"\\sludgemu\\00ABCDEF\\storage",
                               L"\\sludgemu\\00ABCDEF", L"\\sludgemu"};
    for (const wchar_t* level : levels) {
        swprintf_s(out, L"%s%s", data_dir, level);
        CHECK(RemoveDirectoryW(out));
    }
}

void test_title() {
    using GetId = HRESULT(WINAPI*)(RuntimeSelf, u32*);
    using Enumerate = HRESULT(WINAPI*)(RuntimeSelf, u32, u32, void*, decltype(&inspect));
    auto get_id = runtime_method<GetId>(g_runtime_api_XGame, 3);
    auto enumerate = runtime_method<Enumerate>(g_runtime_api_XPackage, 39);
    wchar_t temp[MAX_PATH], dir[MAX_PATH], first[MAX_PATH], second[MAX_PATH], config[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, temp) || !GetTempFileNameW(temp, L"smu", 0, dir) ||
        !DeleteFileW(dir) || !CreateDirectoryW(dir, nullptr)) {
        CHECK(false);
        return;
    }
    swprintf_s(first, L"%s\\first.exe", dir);
    swprintf_s(second, L"%s\\second.exe", dir);
    swprintf_s(config, L"%s\\MicrosoftGame.Config", dir);
    TitleInfo previous = g_title;
    CHECK(put(first, "") && put(second, ""));
    CHECK(title_resolve(second, &g_title, nullptr, 0));
    u32 id = 42;
    CHECK(get_id(nullptr, &id) == HRESULT_FROM_WIN32(ERROR_NOT_FOUND) && id == 42);
    CHECK(get_id(nullptr, nullptr) == E_INVALIDARG);
    CHECK(put(config,
        "<Game xmlns:ext='urn:test'><!--<TitleId>11111111</TitleId>--><ext:TitleId>22222222</ext:TitleId>"
        "<Identity Publisher='CN=Studio &amp; Co' Name='Sample.Game' Version='1.2.3.65535' ResourceId='Main'/>"
        "<TitleId> 00abcDef </TitleId><MSAAppId>0000123456789012</MSAAppId><StoreId>TESTPRODUCT1</StoreId>"
        "<ShellVisuals PublisherDisplayName='Studio' DefaultDisplayName='Default'/><ExecutableList>"
        "<Executable Name='first.exe' Id='First'/><Executable Name='SECOND.exe' Id='Second' "
        "OverrideDisplayName='Second &amp; Final'/></ExecutableList>"
        "<VirtualMachine><XboxAnacondaTitleMemory>Advanced</XboxAnacondaTitleMemory></VirtualMachine>"
        "<PersistentLocalStorage><SizeMB>12</SizeMB></PersistentLocalStorage></Game>"));
    CHECK(title_resolve(dir, &g_title, nullptr, 0));
    CHECK(!wcscmp(g_title.exe_path, first) && !strcmp(g_title.application_id, "First"));
    CHECK(title_resolve(second, &g_title, nullptr, 0));
    CHECK(!strcmp(g_title.application_id, "Second") && !strcmp(g_title.msa_app_id, "0000123456789012"));
    CHECK(!strcmp(g_title.package_publisher, "CN=Studio & Co"));
    CHECK(!strcmp(g_title.package_name, "Sample.Game") && !strcmp(g_title.resource_id, "Main"));
    CHECK(g_title.advanced_memory_series_x && !g_title.advanced_memory_series_s && g_title.pls_quota == MiB(12));
    CHECK(get_id(nullptr, &id) == S_OK && id == 0xabcdef);
    bool seen = false;
    CHECK(enumerate(nullptr, 0, 0, &seen, inspect) == S_OK && seen);
    CHECK(!g_title.xbox_one);
    CHECK(put(config, "<Game><ExecutableList><Executable Name='first.exe' TargetDeviceFamily='XboxOne'/>"
                      "<Executable Name='second.exe' TargetDeviceFamily='Scarlett'/></ExecutableList>"
                      "<VirtualMachine><XboxOneXTitleMemory>Advanced</XboxOneXTitleMemory></VirtualMachine></Game>"));
    CHECK(title_resolve(first, &g_title, nullptr, 0));
    CHECK(g_title.xbox_one && g_title.advanced_memory_one_x && !g_title.advanced_memory_series_x);
    CHECK(title_resolve(second, &g_title, nullptr, 0) && !g_title.xbox_one);
    // A localized name its package's resources don't have is no name: the executable's is used.
    CHECK(
        put(config, "<Game><ShellVisuals DefaultDisplayName='ms-resource:Name' Description='Text'/></Game>"));
    CHECK(title_resolve(second, &g_title, nullptr, 0));
    CHECK(!wcscmp(g_title.display_name, L"second.exe") && !strcmp(g_title.description, "Text"));
    CHECK(put(config, "<Game><TitleId>ABCD123X</TitleId></Game>"));
    CHECK(!title_resolve(second, &g_title, nullptr, 0));
    CHECK(put(config, "<Game><TitleId>11111111</TitleId><TitleId>22222222</TitleId></Game>"));
    CHECK(!title_resolve(second, &g_title, nullptr, 0));
    CHECK(put(config, "<Game><Identity Name='Bare'/><ExecutableList>"
                      "<Executable Name='first.exe' Id='First'/></ExecutableList></Game>"));
    CHECK(title_resolve(second, &g_title, nullptr, 0));
    CHECK(!g_title.application_id[0] && !g_title.msa_app_id[0] && g_title.version_major == 1);
    CHECK(get_id(nullptr, &id) == HRESULT_FROM_WIN32(ERROR_NOT_FOUND));
    // Page protections of the Xbox One's first system layer: the GPU writes unless told otherwise.
    CHECK(kernelx_console_protect(PAGE_READWRITE) == (PAGE_READWRITE | PAGE_GRAPHICS_READWRITE));
    CHECK(kernelx_console_protect(PAGE_READWRITE | 0x30000) ==
          (PAGE_READWRITE | PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_COHERENT));
    check_data_drives(dir);
    g_title = previous;
    CHECK(DeleteFileW(config) && DeleteFileW(first) && DeleteFileW(second) && RemoveDirectoryW(dir));
}
