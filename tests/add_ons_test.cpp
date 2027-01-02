#include "core/title.h"
#include "core/vfs.h"
#include "common/str.h"
#include "hle/kernel/overrides.h"
#include "hle/winrt/winrt.h"
#include "hle/xgameruntime/async.h"
#include "runtime_test.h"
#include "test.h"

extern const RuntimeApi g_runtime_api_XPackage;
extern const RuntimeApi g_runtime_api_XStore;

// What winrt/package.cpp needs of winrt.cpp, which would pull in the loader.
HRESULT winrt_string(const char* text, HSTRING* out) {
    wchar_t wide[256];
    str_to_wide(wide, ARRAY_COUNT(wide), text);
    return WindowsCreateString(wide, (UINT32)wcslen(wide), out);
}
HRESULT STDMETHODCALLTYPE WinRtWeakSource::GetWeakReference(IWeakReference**) {
    return E_NOTIMPL;
}
void WinRtWeakReference::clear() {}

namespace {
struct AddOnLicense {
    char sku[18];
    char token[64];
    bool active;
    s64 expiration;
};
struct CanLicense {
    char sku[5];
    u32 status;
};
struct Package { // the start of XPackageDetails
    const char* id;
    u64 version;
    u32 kind;
};

static void* const k_context = (void*)1;

static bool put(const wchar_t* path, const char* content) {
    FILE* f = _wfopen(path, L"wb");
    if (!f)
        return false;
    bool ok = fputs(content, f) >= 0;
    return !fclose(f) && ok;
}

// Calls a method by its slot, as the title does.
template <typename... Args> static HRESULT call(IInspectable* object, u32 slot, Args... args) {
    using Method = HRESULT(STDMETHODCALLTYPE*)(IInspectable*, Args...);
    return ((Method)(*(void***)object)[slot])(object, args...);
}

static bool CALLBACK count_package(void* context, const Package* package) {
    CHECK(package->kind == 1 && !strcmp(package->id, "TESTADDON001"));
    ++*(u32*)context;
    return true;
}

static bool CALLBACK count_product(const char* const* product, void* context) {
    CHECK(!strcmp(product[0], "TESTADDON001") && !strcmp(product[1], "Add-on"));
    ++*(u32*)context;
    return true;
}

static void check_find_packages() {
    const WinRtClass* manager_class = nullptr;
    for (u32 i = 0; i < g_package_class_count; i++)
        if (wcsstr(g_package_classes[i].name, L"DownloadableContentPackageManager"))
            manager_class = &g_package_classes[i];
    IInspectable* manager = nullptr;
    CHECK(manager_class && manager_class->activate(&manager) == S_OK);
    if (!manager)
        return;
    const u32 expected[] = {1, 1, 0, 1}; // by filter; 2 is related titles only
    for (s32 filter = 0; filter < 4; filter++) {
        WinRtListInterface* list = nullptr;
        u32 size = 42;
        CHECK(call(manager, 6, filter, &list) == S_OK && list->get_Size(&size) == S_OK);
        CHECK(size == expected[filter]);
        IInspectable* package = nullptr;
        if (size == 1 && list->GetAt(0, &package) == S_OK) {
            HSTRING text = nullptr;
            boolean mounted = true, trial = true, licensed = false;
            CHECK(call(package, 11, &mounted) == S_OK && !mounted);
            CHECK(call(package, 17, &text) == S_OK);
            CHECK(!wcscmp(WindowsGetStringRawBuffer(text, nullptr), L"G:\\TESTADDON001"));
            WindowsDeleteString(text);
            CHECK(call(package, 11, &mounted) == S_OK && mounted);
            CHECK(call(package, 19, &trial, &licensed) == S_OK && !trial && licensed);
            package->Release();
        }
        CHECK(list->GetAt(size, &package) == E_BOUNDS);
        list->Release();
    }
    manager->Release();
}

static void run(XAsyncBlock* block) {
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, block->queue, TASK_PORT_WORK, 0));
    CHECK(XAsyncGetStatus(nullptr, block, false) == S_OK);
}

static void check_store(u32 installed) {
    using Query = HRESULT(WINAPI*)(RuntimeSelf, void*, XAsyncBlock*);
    using Count = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, u32*);
    using Licenses = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, u32, AddOnLicense*);
    using CanAcquire = HRESULT(WINAPI*)(RuntimeSelf, void*, const char*, XAsyncBlock*);
    using CanResult = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, CanLicense*);
    using Products = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, u32, XAsyncBlock*);
    using Handle = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, void**);
    using Enumerate = HRESULT(WINAPI*)(RuntimeSelf, void*, void*, decltype(&count_product));
    TaskQueue* queue = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) ==
          S_OK);

    XAsyncBlock block = {queue};
    CHECK(runtime_method<Query>(g_runtime_api_XStore, 30)(nullptr, k_context, &block) == S_OK);
    run(&block);
    u32 count = 42;
    CHECK(runtime_method<Count>(g_runtime_api_XStore, 31)(nullptr, &block, &count) == S_OK);
    CHECK(count == installed);
    AddOnLicense license = {};
    CHECK(runtime_method<Licenses>(g_runtime_api_XStore, 32)(nullptr, &block, count, &license) == S_OK);
    if (installed)
        CHECK(!strcmp(license.sku, "TESTADDON001/0010") && license.active && license.expiration > 0);

    for (const char* id : {"TESTADDON001", "TESTADDON002"}) {
        block = {queue};
        CHECK(runtime_method<CanAcquire>(g_runtime_api_XStore, 26)(nullptr, k_context, id, &block) == S_OK);
        run(&block);
        CanLicense can = {};
        CHECK(runtime_method<CanResult>(g_runtime_api_XStore, 27)(nullptr, &block, &can) == S_OK);
        CHECK(can.status == (installed && !strcmp(id, "TESTADDON001") ? 1u : 0u));
    }

    for (u16 slot : {5, 9}) {       // associated and entitled products; each one's result is the next slot
        for (u32 kind : {1u, 2u}) { // consumables, durables
            block = {queue};
            CHECK(runtime_method<Products>(g_runtime_api_XStore, slot)(nullptr, k_context, kind, 25,
                                                                       &block) == S_OK);
            run(&block);
            void* products = nullptr;
            CHECK(runtime_method<Handle>(g_runtime_api_XStore, slot + 1)(nullptr, &block, &products) == S_OK);
            count = 0;
            CHECK(runtime_method<Enumerate>(g_runtime_api_XStore, 15)(nullptr, products, &count,
                                                                      count_product) == S_OK);
            CHECK(count == (kind == 2 ? installed : 0));
        }
    }
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
}

static void check_mount(const wchar_t* add_on_dir) {
    using Enumerate = HRESULT(WINAPI*)(RuntimeSelf, u32, u32, void*, decltype(&count_package));
    using Mount = HRESULT(WINAPI*)(RuntimeSelf, const char*, XAsyncBlock*);
    using Result = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, void**);
    using PathSize = HRESULT(WINAPI*)(RuntimeSelf, void*, usize*);
    using Path = HRESULT(WINAPI*)(RuntimeSelf, void*, usize, char*);
    u32 count = 0;
    CHECK(runtime_method<Enumerate>(g_runtime_api_XPackage, 39)(nullptr, 1, 0, &count, count_package) ==
          S_OK);
    CHECK(count == 1);
    XAsyncBlock block = {};
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &block.queue) ==
          S_OK);
    TaskQueue* queue = block.queue;
    auto mount = runtime_method<Mount>(g_runtime_api_XPackage, 37);
    CHECK(FAILED(mount(nullptr, "TESTADDON002", &block)));
    CHECK(mount(nullptr, "TESTADDON001", &block) == S_OK);
    run(&block);
    void* handle = nullptr;
    CHECK(runtime_method<Result>(g_runtime_api_XPackage, 38)(nullptr, &block, &handle) == S_OK);
    usize size = 0;
    char path[64];
    CHECK(runtime_method<PathSize>(g_runtime_api_XPackage, 24)(nullptr, handle, &size) == S_OK);
    auto get_path = runtime_method<Path>(g_runtime_api_XPackage, 25);
    CHECK(get_path(nullptr, handle, size - 1, path) == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER));
    CHECK(get_path(nullptr, handle, size, path) == S_OK && !strcmp(path, "G:\\TESTADDON001"));
    xtask_queue<FnQueueClose>(17)(nullptr, queue);

    wchar_t out[MAX_PATH], expected[MAX_PATH];
    swprintf_s(expected, L"%s\\data\\a.bin", add_on_dir);
    CHECK(vfs_translate(L"G:\\TESTADDON001/data//a.bin", out, MAX_PATH) && !wcscmp(out, expected));
    CHECK(vfs_translate(L"G:/testaddon001", out, MAX_PATH) && !wcscmp(out, add_on_dir));
    swprintf_s(expected, L"%s\\TESTADDON0012\\a.bin", g_title.dir);
    CHECK(vfs_translate(L"G:\\TESTADDON0012\\a.bin", out, MAX_PATH) && !wcscmp(out, expected));
    // Add-ons are as read-only as the title's package.
    auto create =
        host_override<decltype(&CreateFileW)>(g_file_overrides, g_file_override_count, "CreateFileW");
    HANDLE f = create(L"G:\\TESTADDON001\\MicrosoftGame.Config", GENERIC_READ, FILE_SHARE_READ, nullptr,
                      OPEN_EXISTING, 0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    if (f != INVALID_HANDLE_VALUE)
        CloseHandle(f);
    f = create(L"G:\\TESTADDON001\\new", GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    CHECK(f == INVALID_HANDLE_VALUE && GetLastError() == ERROR_WRITE_PROTECT);
}
} // namespace

void test_add_ons() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], path[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, temp) || !GetTempFileNameW(temp, L"smu", 0, root) || !DeleteFileW(root) ||
        !CreateDirectoryW(root, nullptr)) {
        CHECK(false);
        return;
    }
    // A malformed add-on in the title's folder; a good one and another title's beside it.
    const struct {
        const wchar_t* dir;
        const char* config;
    } packages[] = {
        {L"Title", "<Game><Identity Name='Sample.Game'/><StoreId>TESTPRODUCT1</StoreId><ExecutableList>"
                   "<Executable Name='game.exe'/></ExecutableList></Game>"},
        {L"Title\\Broken", "<Game><StoreId>TESTADDON003</StoreId><AllowedProducts>"
                           "<AllowedProduct>TESTPRODUCT1</AllowedProduct>"},
        {L"Add-on",
         "<Game><Identity Name='Sample.AddOn' Publisher='CN=Studio' Version='1.2.3.4'/>"
         "<ShellVisuals DefaultDisplayName='Add-on'/><StoreId>TESTADDON001</StoreId>"
         "<AllowedProducts><AllowedProduct>TESTPRODUCT1</AllowedProduct></AllowedProducts>"
         "<DesktopRegistration><MainPackageDependency Name='Sample.Game'/></DesktopRegistration></Game>"},
        {L"Other", "<Game><StoreId>TESTADDON002</StoreId><AllowedProducts>"
                   "<AllowedProduct>TESTPRODUCT2</AllowedProduct></AllowedProducts></Game>"},
    };
    for (const auto& package : packages) {
        swprintf_s(path, L"%s\\%s", root, package.dir);
        CHECK(CreateDirectoryW(path, nullptr));
        wcscat_s(path, L"\\MicrosoftGame.Config");
        CHECK(put(path, package.config));
    }
    swprintf_s(path, L"%s\\Title\\game.exe", root);
    CHECK(put(path, ""));

    TitleInfo previous = g_title;
    swprintf_s(path, L"%s\\Title", root);
    CHECK(title_resolve(path, &g_title, nullptr, 0));
    check_store(0);
    title_find_add_ons();
    CHECK(g_add_ons.count == 1);
    if (g_add_ons.count == 1) {
        swprintf_s(path, L"%s\\Add-on", root);
        CHECK(!_wcsicmp(g_add_ons[0].dir, path) && !strcmp(g_add_ons[0].store_id, "TESTADDON001"));
        check_find_packages();
        check_store(1);
        check_mount(path);
        // A title without a store id is found by its package name.
        g_title.store_id[0] = 0;
        title_find_add_ons();
        CHECK(g_add_ons.count == 1);
    }
    g_add_ons.clear();
    g_title = previous;

    swprintf_s(path, L"%s\\Title\\game.exe", root);
    CHECK(DeleteFileW(path));
    for (u32 i = ARRAY_COUNT(packages); i-- > 0;) {
        swprintf_s(path, L"%s\\%s\\MicrosoftGame.Config", root, packages[i].dir);
        CHECK(DeleteFileW(path));
        *wcsrchr(path, L'\\') = 0;
        CHECK(RemoveDirectoryW(path));
    }
    CHECK(RemoveDirectoryW(root));
}
