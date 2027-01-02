// Windows.ApplicationModel.Package and Windows.Xbox.Management.Deployment: the title's package, which is
// completely installed, and its downloadable content.

#include "hle/winrt/winrt.h"

#include <stdio.h>
#include <stdlib.h>

#include "common/str.h"
#include "core/title.h"
#include "core/vfs.h"

#include <appmodel.h>
#include <windows.applicationmodel.h>

using namespace ABI::Windows::ApplicationModel;

typedef __FIVectorView_1_Windows__CApplicationModel__CPackage PackageList;

// A name the system derives from a package's identity.
template <u32 N>
static HRESULT make_name(const TitleInfo& package, LONG(WINAPI* make)(const PACKAGE_ID*, UINT32*, PWSTR),
                         wchar_t (&name)[N]) {
    wchar_t text[ARRAY_COUNT(package.package_name)];
    wchar_t publisher[ARRAY_COUNT(package.package_publisher)];
    wchar_t resource[ARRAY_COUNT(package.resource_id)];
    str_to_wide(text, ARRAY_COUNT(text), package.package_name);
    str_to_wide(publisher, ARRAY_COUNT(publisher), package.package_publisher);
    str_to_wide(resource, ARRAY_COUNT(resource), package.resource_id);
    PACKAGE_ID id = {};
    id.processorArchitecture = PROCESSOR_ARCHITECTURE_AMD64;
    id.version.Major = package.version_major;
    id.version.Minor = package.version_minor;
    id.version.Build = package.version_build;
    id.version.Revision = package.version_revision;
    id.name = text;
    id.publisher = publisher;
    id.resourceId = resource;
    UINT32 length = N;
    return HRESULT_FROM_WIN32(make(&id, &length, name));
}

struct TitlePackageId : WinRtObject<IPackageId> {
    TitlePackageId() : WinRtObject(L"Windows.ApplicationModel.PackageId") {}
    HRESULT STDMETHODCALLTYPE get_Name(HSTRING* value) override {
        return winrt_string(g_title.package_name, value);
    }
    HRESULT STDMETHODCALLTYPE get_Version(PackageVersion* value) override {
        *value = {g_title.version_major, g_title.version_minor, g_title.version_build,
                  g_title.version_revision};
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Architecture(ABI::Windows::System::ProcessorArchitecture* value) override {
        *value = ABI::Windows::System::ProcessorArchitecture_X64;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_ResourceId(HSTRING* value) override {
        return winrt_string(g_title.resource_id, value);
    }
    HRESULT STDMETHODCALLTYPE get_Publisher(HSTRING* value) override {
        wchar_t publisher[ARRAY_COUNT(g_title.package_publisher)];
        str_to_wide(publisher, ARRAY_COUNT(publisher), g_title.package_publisher);
        return WindowsCreateString(publisher, (UINT32)wcslen(publisher), value);
    }
    HRESULT STDMETHODCALLTYPE get_PublisherId(HSTRING* value) override {
        wchar_t name[PACKAGE_FAMILY_NAME_MAX_LENGTH + 1];
        HRESULT hr = make_name(g_title, PackageFamilyNameFromId, name);
        const wchar_t* id = SUCCEEDED(hr) ? wcsrchr(name, L'_') + 1 : nullptr; // ends the family name
        return id ? WindowsCreateString(id, (UINT32)wcslen(id), value) : hr;
    }
    HRESULT STDMETHODCALLTYPE get_FullName(HSTRING* value) override {
        wchar_t name[PACKAGE_FULL_NAME_MAX_LENGTH + 1];
        HRESULT hr = make_name(g_title, PackageFullNameFromId, name);
        return SUCCEEDED(hr) ? WindowsCreateString(name, (UINT32)wcslen(name), value) : hr;
    }
    HRESULT STDMETHODCALLTYPE get_FamilyName(HSTRING* value) override {
        wchar_t name[PACKAGE_FAMILY_NAME_MAX_LENGTH + 1];
        HRESULT hr = make_name(g_title, PackageFamilyNameFromId, name);
        return SUCCEEDED(hr) ? WindowsCreateString(name, (UINT32)wcslen(name), value) : hr;
    }
};

static TitlePackageId g_package_id;

struct TitlePackage : WinRtObject<IPackage> {
    TitlePackage() : WinRtObject(L"Windows.ApplicationModel.Package") {}
    HRESULT STDMETHODCALLTYPE get_Id(IPackageId** value) override {
        g_package_id.AddRef();
        *value = &g_package_id;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_InstalledLocation(ABI::Windows::Storage::IStorageFolder**) override {
        return WINRT_NOT_IMPLEMENTED();
    }
    HRESULT STDMETHODCALLTYPE get_IsFramework(boolean* value) override {
        *value = false;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Dependencies(PackageList**) override { return WINRT_NOT_IMPLEMENTED(); }
};

static TitlePackage g_package;

struct PackageStatics : WinRtObject<IPackageStatics> {
    PackageStatics() : WinRtObject(L"Windows.ApplicationModel.Package") {}
    HRESULT STDMETHODCALLTYPE get_Current(IPackage** value) override {
        g_package.AddRef();
        *value = &g_package;
        return S_OK;
    }
};

struct TransferWatcherInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_ChunkIds(WinRtListInterface** value) = 0;
    WINRT_EVENT_SLOTS(ChunkCompleted);
    WINRT_EVENT_SLOTS(ProgressChanged);
    WINRT_EVENT_SLOTS(TransferCompleted);
};

struct ChunkCompletedArgsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_ChunkId(u32* value) = 0;
};

struct ChunkCompletedArgs : WinRtObject<ChunkCompletedArgsInterface> {
    u32 m_chunk_id;
    ChunkCompletedArgs(u32 chunk_id)
        : WinRtObject(L"Windows.Xbox.Management.Deployment.ChunkCompletedEventArgs"), m_chunk_id(chunk_id) {}
    HRESULT STDMETHODCALLTYPE get_ChunkId(u32* value) override {
        *value = m_chunk_id;
        return S_OK;
    }
};

// shortcut: an unpacked package doesn't say which chunks it had, so every id below this counts as one. Read
// the ids from the package itself once packed ones run, or for a title with higher ids.
#define PACKAGE_CHUNK_IDS 16384

struct TransferWatcher : WinRtObject<TransferWatcherInterface> {
    TransferWatcher() : WinRtObject(L"Windows.Xbox.Management.Deployment.PackageTransferWatcher") {}
    HRESULT STDMETHODCALLTYPE get_ChunkIds(WinRtListInterface** value) override {
        *value = new WinRtList(nullptr, __uuidof(IInspectable));
        return S_OK;
    }
    // Titles learn from this event which chunks they have, so it comes for the ones that are there already.
    HRESULT STDMETHODCALLTYPE add_ChunkCompleted(WinRtHandler* handler,
                                                 EventRegistrationToken* token) override {
        token->value = 1;
        for (u32 id = 0; id < PACKAGE_CHUNK_IDS; id++) {
            ChunkCompletedArgs* args = new ChunkCompletedArgs(id);
            handler->Invoke(this, args);
            args->Release();
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE remove_ChunkCompleted(EventRegistrationToken) override { return S_OK; }
    WINRT_EVENT(ProgressChanged)
    WINRT_EVENT(TransferCompleted)
};

MIDL_INTERFACE("a306e506-12f9-460a-b0ae-50ba328c786c")
TransferWatcherStaticsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE CreateForChunks(IPackage * package, IInspectable * chunk_ids,
                                                      TransferWatcherInterface * *watcher) = 0;
    virtual HRESULT STDMETHODCALLTYPE Create(IPackage * package, TransferWatcherInterface * *watcher) = 0;
};

struct TransferWatcherStatics : WinRtObject<TransferWatcherStaticsInterface> {
    TransferWatcherStatics() : WinRtObject(L"Windows.Xbox.Management.Deployment.PackageTransferWatcher") {}
    HRESULT STDMETHODCALLTYPE CreateForChunks(IPackage* package, IInspectable*,
                                              TransferWatcherInterface** watcher) override {
        return Create(package, watcher);
    }
    HRESULT STDMETHODCALLTYPE Create(IPackage*, TransferWatcherInterface** watcher) override {
        *watcher = new TransferWatcher();
        return S_OK;
    }
};

struct TransferManagerInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE UpdateInstallOrder(IInspectable* chunk_ids, s32 behavior) = 0;
    virtual HRESULT STDMETHODCALLTYPE IsChunkInstalled(u32 chunk_id, boolean* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE AreChunksInstalled(IInspectable* chunk_ids, boolean* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE Slot9(HSTRING text, void* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Transfer(s32* value) = 0; // what is under way
};

struct TransferManager : WinRtObject<TransferManagerInterface> {
    TransferManager() : WinRtObject(L"Windows.Xbox.Management.Deployment.PackageTransferManager") {}
    HRESULT STDMETHODCALLTYPE UpdateInstallOrder(IInspectable*, s32) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE IsChunkInstalled(u32, boolean* value) override {
        *value = true;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE AreChunksInstalled(IInspectable*, boolean* value) override {
        *value = true;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Slot9(HSTRING, void*) override { return WINRT_NOT_IMPLEMENTED(); }
    HRESULT STDMETHODCALLTYPE get_Transfer(s32* value) override {
        *value = 0; // nothing
        return S_OK;
    }
};

static TransferManager g_transfer_manager;

MIDL_INTERFACE("d6cf4cae-9eb1-4cbe-b426-7e75d429f846")
TransferManagerStaticsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Current(TransferManagerInterface * *manager) = 0;
    virtual HRESULT STDMETHODCALLTYPE Create(IPackage * package, TransferManagerInterface * *manager) = 0;
};

struct TransferManagerStatics : WinRtObject<TransferManagerStaticsInterface> {
    TransferManagerStatics() : WinRtObject(L"Windows.Xbox.Management.Deployment.PackageTransferManager") {}
    HRESULT STDMETHODCALLTYPE get_Current(TransferManagerInterface** manager) override {
        g_transfer_manager.AddRef();
        *manager = &g_transfer_manager;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Create(IPackage*, TransferManagerInterface** manager) override {
        return get_Current(manager);
    }
};

MIDL_INTERFACE("971feaaf-98f8-4038-b8c1-3a5f1a043b97")
ContentManagerInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE FindPackages(s32 filter, WinRtListInterface * *packages) = 0;
    WINRT_EVENT_SLOTS(DownloadableContentPackageInstallCompleted);
    WINRT_EVENT_SLOTS(DownloadableContentPackageInstallCompletedWithDetails);
};

static const IID k_iid_content_list = {
    0xa4bc9ce8, 0xd7a3, 0x5781, {0x8d, 0xb4, 0xd2, 0x72, 0x07, 0x57, 0xa8, 0x72}};

MIDL_INTERFACE("696996e9-f0f6-4497-a05e-514d915b7d05")
ContentPackageInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_TitleId(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ContentId(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ProductId(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_PackageFullName(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_MountPath(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsMounted(boolean * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ContentType(u32 * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_DisplayName(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Description(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Publisher(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Version(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE Mount(HSTRING * path) = 0;
    virtual HRESULT STDMETHODCALLTYPE Unmount() = 0;
    virtual HRESULT STDMETHODCALLTYPE CheckLicense(boolean * trial, boolean * licensed) = 0;
    WINRT_EVENT_SLOTS(LicenseTerminated);
};

// An add-on package. Its files are always there, so mounting only tells where.
struct ContentPackage : WinRtObject<ContentPackageInterface> {
    const TitleInfo& m_info;
    bool m_mounted = false;
    ContentPackage(const TitleInfo& info)
        : WinRtObject(L"Windows.Xbox.Management.Deployment.DownloadableContentPackage",
                      __uuidof(ContentPackageInterface)),
          m_info(info) {}
    HRESULT STDMETHODCALLTYPE get_TitleId(HSTRING* value) override {
        // NOTE: assumed to be the base title's, in decimal as XboxLiveConfiguration's.
        char text[16];
        snprintf(text, sizeof(text), "%lu", strtoul(g_title.title_id, nullptr, 16));
        return winrt_string(text, value);
    }
    // NOTE: the console has GUIDs from the packed file here. A folder doesn't have them, so both are the
    // store id.
    HRESULT STDMETHODCALLTYPE get_ContentId(HSTRING* value) override {
        return winrt_string(m_info.store_id, value);
    }
    HRESULT STDMETHODCALLTYPE get_ProductId(HSTRING* value) override {
        return winrt_string(m_info.store_id, value);
    }
    HRESULT STDMETHODCALLTYPE get_PackageFullName(HSTRING* value) override {
        wchar_t name[PACKAGE_FULL_NAME_MAX_LENGTH + 1];
        HRESULT hr = make_name(m_info, PackageFullNameFromId, name);
        return SUCCEEDED(hr) ? WindowsCreateString(name, (UINT32)wcslen(name), value) : hr;
    }
    HRESULT STDMETHODCALLTYPE get_MountPath(HSTRING* value) override {
        char path[MAX_PATH] = {};
        if (m_mounted)
            vfs_add_on_path(m_info, path, sizeof(path));
        return winrt_string(path, value);
    }
    HRESULT STDMETHODCALLTYPE get_IsMounted(boolean* value) override {
        *value = m_mounted;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_ContentType(u32* value) override {
        *value = 0; // NOTE: what its values mean isn't known
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_DisplayName(HSTRING* value) override {
        return WindowsCreateString(m_info.display_name, (UINT32)wcslen(m_info.display_name), value);
    }
    HRESULT STDMETHODCALLTYPE get_Description(HSTRING* value) override {
        return winrt_string(m_info.description, value);
    }
    HRESULT STDMETHODCALLTYPE get_Publisher(HSTRING* value) override {
        return winrt_string(m_info.publisher_display_name, value);
    }
    HRESULT STDMETHODCALLTYPE get_Version(HSTRING* value) override {
        char text[32];
        snprintf(text, sizeof(text), "%u.%u.%u.%u", m_info.version_major, m_info.version_minor,
                 m_info.version_build, m_info.version_revision);
        return winrt_string(text, value);
    }
    HRESULT STDMETHODCALLTYPE Mount(HSTRING* path) override {
        m_mounted = true;
        return get_MountPath(path);
    }
    HRESULT STDMETHODCALLTYPE Unmount() override {
        m_mounted = false;
        return S_OK;
    }
    // NOTE: the first value is taken to tell a trial license; the console's type information has no name.
    HRESULT STDMETHODCALLTYPE CheckLicense(boolean* trial, boolean* licensed) override {
        *trial = false;
        *licensed = true;
        return S_OK;
    }
    WINRT_EVENT(LicenseTerminated)
};

enum InstalledPackagesFilter : s32 {
    ALL_RELATED_PACKAGES = 0,
    CURRENT_TITLE_ONLY = 1,
    RELATED_TITLES_ONLY = 2,
    ALL_DOWNLOADABLE_CONTENT_ONLY = 3,
};

struct ContentManager : WinRtObject<ContentManagerInterface> {
    ContentManager()
        : WinRtObject(L"Windows.Xbox.Management.Deployment.DownloadableContentPackageManager",
                      __uuidof(ContentManagerInterface)) {}
    // NOTE: the filter goes by whose packages to list, not by whether they are installed. All add-ons known
    // here are the current title's, so only the one for other titles leaves them out.
    HRESULT STDMETHODCALLTYPE FindPackages(s32 filter, WinRtListInterface** packages) override {
        WinRtList* list = new WinRtList(nullptr, k_iid_content_list);
        for (u32 i = 0; i < g_add_ons.count && filter != RELATED_TITLES_ONLY; i++) {
            ContentPackage* package = new ContentPackage(g_add_ons[i]);
            list->m_items.push_back(package);
            package->Release();
        }
        *packages = list;
        return S_OK;
    }
    WINRT_EVENT(DownloadableContentPackageInstallCompleted)
    WINRT_EVENT(DownloadableContentPackageInstallCompletedWithDetails)
};

static HRESULT content_manager_activate(IInspectable** instance) {
    *instance = new ContentManager();
    return S_OK;
}

MIDL_INTERFACE("00193376-6a84-4c67-84a5-3b8a8aaea712")
LiveConfigurationInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_TitleId(HSTRING * value) = 0; // in decimal
    virtual HRESULT STDMETHODCALLTYPE get_PrimaryServiceConfigId(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_SandboxId(HSTRING * value) = 0;
};

struct LiveConfiguration : WinRtObject<LiveConfigurationInterface> {
    LiveConfiguration() : WinRtObject(L"Windows.Xbox.Services.XboxLiveConfiguration") {}
    HRESULT STDMETHODCALLTYPE get_TitleId(HSTRING* value) override {
        char text[16];
        snprintf(text, sizeof(text), "%lu", strtoul(g_title.title_id, nullptr, 16));
        return winrt_string(text, value);
    }
    HRESULT STDMETHODCALLTYPE get_PrimaryServiceConfigId(HSTRING* value) override {
        return winrt_string("", value); // there is no service to configure
    }
    HRESULT STDMETHODCALLTYPE get_SandboxId(HSTRING* value) override { return winrt_string("RETAIL", value); }
};

static LiveConfiguration g_live_configuration;

static IInspectable* live_configuration_statics(REFIID iid) {
    return iid == __uuidof(LiveConfigurationInterface) ? &g_live_configuration : nullptr;
}

// Windows.Xbox.ApplicationModel.Store.Product: nothing is ever bought.
MIDL_INTERFACE("76efb705-bdd4-4f6a-8d89-a9511d40afe7")
ProductStaticsInterface : public IInspectable {
    UNKNOWN_SLOT(6);
    UNKNOWN_SLOT(7);
    UNKNOWN_SLOT(8);
    UNKNOWN_SLOT(9);
    UNKNOWN_SLOT(10);
    UNKNOWN_SLOT(11);
    UNKNOWN_SLOT(12);
    WINRT_EVENT_SLOTS(ProductPurchased);
};

struct ProductStatics : WinRtObject<ProductStaticsInterface> {
    ProductStatics() : WinRtObject(L"Windows.Xbox.ApplicationModel.Store.Product") {}
    UNKNOWN(6)
    UNKNOWN(7)
    UNKNOWN(8)
    UNKNOWN(9)
    UNKNOWN(10)
    UNKNOWN(11)
    UNKNOWN(12)
    WINRT_EVENT(ProductPurchased)
};

static IInspectable* product_statics(REFIID iid) {
    static ProductStatics s_statics;
    return iid == __uuidof(ProductStaticsInterface) ? &s_statics : nullptr;
}

// Windows.Xbox.Media.Capture.ApplicationClipCapture: whether the console records what is played. Nothing is
// recorded here, so either is done at once.
MIDL_INTERFACE("82845b56-3150-4058-947a-b567537de0c2")
ClipCaptureStaticsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE Allow(WinRtAsyncInterface** action) = 0; // our names
    virtual HRESULT STDMETHODCALLTYPE Prevent(WinRtAsyncInterface** action) = 0;
};

struct ClipCaptureStatics : WinRtObject<ClipCaptureStaticsInterface> {
    ClipCaptureStatics() : WinRtObject(L"Windows.Xbox.Media.Capture.ApplicationClipCapture") {}
    HRESULT STDMETHODCALLTYPE Allow(WinRtAsyncInterface** action) override {
        *action = new WinRtAsync(nullptr);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Prevent(WinRtAsyncInterface** action) override { return Allow(action); }
};

static IInspectable* clip_capture_statics(REFIID iid) {
    static ClipCaptureStatics s_statics;
    return iid == __uuidof(ClipCaptureStaticsInterface) ? &s_statics : nullptr;
}

static PackageStatics g_package_statics;
static TransferWatcherStatics g_watcher_statics;
static TransferManagerStatics g_manager_statics;

static IInspectable* package_statics(REFIID iid) {
    return iid == __uuidof(IPackageStatics) ? &g_package_statics : nullptr;
}

static IInspectable* watcher_statics(REFIID iid) {
    return iid == __uuidof(TransferWatcherStaticsInterface) ? &g_watcher_statics : nullptr;
}

static IInspectable* manager_statics(REFIID iid) {
    return iid == __uuidof(TransferManagerStaticsInterface) ? &g_manager_statics : nullptr;
}

const WinRtClass g_package_classes[] = {
    {L"Windows.ApplicationModel.Package", package_statics, nullptr},
    {L"Windows.Xbox.Management.Deployment.PackageTransferWatcher", watcher_statics, nullptr},
    {L"Windows.Xbox.Management.Deployment.PackageTransferManager", manager_statics, nullptr},
    {L"Windows.Xbox.Management.Deployment.DownloadableContentPackageManager", nullptr,
     content_manager_activate},
    {L"Windows.Xbox.Services.XboxLiveConfiguration", live_configuration_statics, nullptr},
    {L"Windows.Xbox.ApplicationModel.Store.Product", product_statics, nullptr},
    {L"Windows.Xbox.Media.Capture.ApplicationClipCapture", clip_capture_statics, nullptr},
};
const u32 g_package_class_count = ARRAY_COUNT(g_package_classes);
