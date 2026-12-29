// XStore: licensing, products and purchases.

#include "hle/xgameruntime/runtime_api.h"

#include <stdio.h>
#include <string.h>

#include "common/log.h"
#include "core/title.h"
#include "hle/xgameruntime/async.h"

namespace {

struct StoreGameLicense {
    char sku_store_id[18];
    bool is_active;
    bool is_trial_owned_by_user;
    bool is_disc_license;
    bool is_trial;
    u32 trial_time_remaining_seconds;
    char trial_unique_id[64];
    s64 expiration_date;
};

static_assert(sizeof(StoreGameLicense) == 104, "StoreGameLicense size mismatch");

static void* const k_store_context = (void*)(uintptr_t)0x58535452ull;
static void* const k_store_license = (void*)(uintptr_t)0x58534C49ull;
static volatile LONG64 g_license_changed_token = 0;

static HRESULT WINAPI XStoreCreateContext(RuntimeSelf, void* user, void** context) {
    (void)user;
    if (!context)
        return E_INVALIDARG;
    *context = k_store_context;
    return S_OK;
}

static void WINAPI XStoreCloseContextHandle(RuntimeSelf, void* context) {
    (void)context;
}

static const char k_package_license_identity[] = "XStoreAcquireLicenseForPackageAsync";
static const char k_durable_license_identity[] = "XStoreAcquireLicenseForDurablesAsync";

static HRESULT CALLBACK license_handle_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(void*));
        return S_OK;
    case XASYNC_OP_GET_RESULT:
        *(void**)data->buffer = k_store_license;
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XStoreAcquireLicenseForPackageAsync(RuntimeSelf, void* context,
                                                          const char* package_identifier,
                                                          XAsyncBlock* async) {
    if (!context || !package_identifier || !async)
        return E_INVALIDARG;
    return XAsyncBegin(nullptr, async, nullptr, k_package_license_identity, k_package_license_identity,
                       license_handle_provider);
}

static HRESULT WINAPI XStoreAcquireLicenseForPackageResult(RuntimeSelf, XAsyncBlock* async, void** license) {
    if (!license)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_package_license_identity, sizeof(void*), license, nullptr);
}

static bool WINAPI XStoreIsLicenseValid(RuntimeSelf, void* license) {
    return license == k_store_license;
}

static void WINAPI XStoreCloseLicenseHandle(RuntimeSelf, void* license) {
    (void)license;
}

static HRESULT WINAPI XStoreAcquireLicenseForDurablesAsync(RuntimeSelf, void* context, const char* store_id,
                                                           XAsyncBlock* async) {
    if (!context || !store_id || !async)
        return E_INVALIDARG;
    return XAsyncBegin(nullptr, async, nullptr, k_durable_license_identity, k_durable_license_identity,
                       license_handle_provider);
}

static HRESULT WINAPI XStoreAcquireLicenseForDurablesResult(RuntimeSelf, XAsyncBlock* async, void** license) {
    if (!license)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_durable_license_identity, sizeof(void*), license, nullptr);
}

static const char k_game_license_identity[] = "XStoreQueryGameLicenseAsync";

static HRESULT CALLBACK game_license_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(StoreGameLicense));
        return S_OK;
    case XASYNC_OP_GET_RESULT: {
        StoreGameLicense* lic = (StoreGameLicense*)data->buffer;
        memset(lic, 0, sizeof(*lic));
        const char* id = g_title.store_id[0] ? g_title.store_id : "000000000000";
        snprintf(lic->sku_store_id, sizeof(lic->sku_store_id), "%.17s", id);
        lic->is_active = true;
        return S_OK;
    }
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XStoreQueryGameLicenseAsync(RuntimeSelf, void* context, XAsyncBlock* async) {
    if (!context || !async)
        return E_INVALIDARG;
    return XAsyncBegin(nullptr, async, nullptr, k_game_license_identity, k_game_license_identity,
                       game_license_provider);
}

static HRESULT WINAPI XStoreQueryGameLicenseResult(RuntimeSelf, XAsyncBlock* async,
                                                   StoreGameLicense* license) {
    if (!license)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_game_license_identity, sizeof(StoreGameLicense), license,
                           nullptr);
}

static const char k_addon_licenses_identity[] = "XStoreQueryAddOnLicensesAsync";

static HRESULT CALLBACK addon_licenses_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, 0);
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XStoreQueryAddOnLicensesAsync(RuntimeSelf, void* context, XAsyncBlock* async) {
    if (!context || !async)
        return E_INVALIDARG;
    return XAsyncBegin(nullptr, async, nullptr, k_addon_licenses_identity, k_addon_licenses_identity,
                       addon_licenses_provider);
}

static HRESULT WINAPI XStoreQueryAddOnLicensesResultCount(RuntimeSelf, XAsyncBlock* async, u32* count) {
    if (!count)
        return E_INVALIDARG;
    HRESULT hr = XAsyncGetStatus(nullptr, async, false);
    if (FAILED(hr))
        return hr;
    *count = 0;
    return S_OK;
}

static HRESULT WINAPI XStoreQueryAddOnLicensesResult(RuntimeSelf, XAsyncBlock* async, u32 count,
                                                     void* licenses) {
    (void)count;
    (void)licenses;
    return XAsyncGetStatus(nullptr, async, false);
}

static HRESULT WINAPI XStoreRegisterGameLicenseChanged(RuntimeSelf, void* context, void* queue,
                                                       void* cb_context, void* callback, u64* token) {
    (void)queue;
    (void)cb_context;
    if (!context || !callback || !token)
        return E_INVALIDARG;
    *token = (u64)InterlockedIncrement64(&g_license_changed_token);
    return S_OK;
}

static bool WINAPI XStoreUnregisterGameLicenseChanged(RuntimeSelf, void* context, u64 token, bool wait) {
    (void)context;
    (void)token;
    (void)wait;
    return true;
}

static HRESULT WINAPI XStoreRegisterPackageLicenseLost(RuntimeSelf, void* license, void* queue,
                                                       void* cb_context, void* callback, u64* token) {
    (void)queue;
    (void)cb_context;
    if (!license || !callback || !token)
        return E_INVALIDARG;
    *token = (u64)InterlockedIncrement64(&g_license_changed_token);
    return S_OK;
}

static bool WINAPI XStoreUnregisterPackageLicenseLost(RuntimeSelf, void* license, u64 token, bool wait) {
    (void)license;
    (void)token;
    (void)wait;
    return true;
}

} // namespace

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XStore_provider = {
    0x0dd112ac, 0x7c24, 0x448c, {0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c}};
static const GUID k_XStore_iids[] = {
    {0xb09d803c, 0x2414, 0x4a05, {0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44}},
    {0x2d42fea5, 0xe71d, 0x4b76, {0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d}},
    {0x60b09f4e, 0x1b85, 0x45b1, {0x82, 0x6c, 0x16, 0x91, 0x18, 0xe2, 0x30, 0xe1}},
    {0x5c48dedf, 0x0b67, 0x4492, {0xa4, 0xb5, 0x68, 0x29, 0xb8, 0xe7, 0x96, 0xe1}},
    {0xde3dbdd4, 0x0b37, 0x4bdb, {0xa1, 0x0e, 0xac, 0xf3, 0xa3, 0x54, 0xd0, 0x6a}},
};
static const RuntimeMethod k_XStore_methods[] = {
    {3, "XStoreCreateContext", (void*)&XStoreCreateContext},
    {4, "XStoreCloseContextHandle", (void*)&XStoreCloseContextHandle},
    {5, "XStoreQueryAssociatedProductsAsync", nullptr},
    {6, "XStoreQueryAssociatedProductsResult", nullptr},
    {7, "XStoreQueryProductsAsync", nullptr},
    {8, "XStoreQueryProductsResult", nullptr},
    {9, "XStoreQueryEntitledProductsAsync", nullptr},
    {10, "XStoreQueryEntitledProductsResult", nullptr},
    {11, "XStoreQueryProductForCurrentGameAsync", nullptr},
    {12, "XStoreQueryProductForCurrentGameResult", nullptr},
    {13, "XStoreQueryProductForPackageAsync", nullptr},
    {14, "XStoreQueryProductForPackageResult", nullptr},
    {15, "XStoreEnumerateProductsQuery", nullptr},
    {16, "XStoreProductsQueryHasMorePages", nullptr},
    {17, "XStoreProductsQueryNextPageAsync", nullptr},
    {18, "XStoreProductsQueryNextPageResult", nullptr},
    {19, "XStoreCloseProductsQueryHandle", nullptr},
    {20, "XStoreAcquireLicenseForPackageAsync", (void*)&XStoreAcquireLicenseForPackageAsync},
    {21, "XStoreAcquireLicenseForPackageResult", (void*)&XStoreAcquireLicenseForPackageResult},
    {22, "XStoreIsLicenseValid", (void*)&XStoreIsLicenseValid},
    {23, "XStoreCloseLicenseHandle", (void*)&XStoreCloseLicenseHandle},
    {24, "XStoreCanAcquireLicenseForStoreIdAsync", nullptr},
    {25, "XStoreCanAcquireLicenseForStoreIdResult", nullptr},
    {26, "XStoreCanAcquireLicenseForPackageAsync", nullptr},
    {27, "XStoreCanAcquireLicenseForPackageResult", nullptr},
    {28, "XStoreQueryGameLicenseAsync", (void*)&XStoreQueryGameLicenseAsync},
    {29, "XStoreQueryGameLicenseResult", (void*)&XStoreQueryGameLicenseResult},
    {30, "XStoreQueryAddOnLicensesAsync", (void*)&XStoreQueryAddOnLicensesAsync},
    {31, "XStoreQueryAddOnLicensesResultCount", (void*)&XStoreQueryAddOnLicensesResultCount},
    {32, "XStoreQueryAddOnLicensesResult", (void*)&XStoreQueryAddOnLicensesResult},
    {33, "XStoreQueryConsumableBalanceRemainingAsync", nullptr},
    {34, "XStoreQueryConsumableBalanceRemainingResult", nullptr},
    {35, "XStoreReportConsumableFulfillmentAsync", nullptr},
    {36, "XStoreReportConsumableFulfillmentResult", nullptr},
    {37, "XStoreGetUserCollectionsIdAsync", nullptr},
    {38, "XStoreGetUserCollectionsIdResultSize", nullptr},
    {39, "XStoreGetUserCollectionsIdResult", nullptr},
    {40, "XStoreGetUserPurchaseIdAsync", nullptr},
    {41, "XStoreGetUserPurchaseIdResultSize", nullptr},
    {42, "XStoreGetUserPurchaseIdResult", nullptr},
    {43, "XStoreQueryLicenseTokenAsync", nullptr},
    {44, "XStoreQueryLicenseTokenResultSize", nullptr},
    {45, "XStoreQueryLicenseTokenResult", nullptr},
    {49, "XStoreShowPurchaseUIAsync", nullptr},
    {50, "XStoreShowPurchaseUIResult", nullptr},
    {51, "XStoreShowRateAndReviewUIAsync", nullptr},
    {52, "XStoreShowRateAndReviewUIResult", nullptr},
    {53, "XStoreShowRedeemTokenUIAsync", nullptr},
    {54, "XStoreShowRedeemTokenUIResult", nullptr},
    {55, "XStoreQueryGameAndDlcPackageUpdatesAsync", nullptr},
    {56, "XStoreQueryGameAndDlcPackageUpdatesResultCount", nullptr},
    {57, "XStoreQueryGameAndDlcPackageUpdatesResult", nullptr},
    {58, "XStoreDownloadPackageUpdatesAsync", nullptr},
    {59, "XStoreDownloadPackageUpdatesResult", nullptr},
    {60, "XStoreDownloadAndInstallPackageUpdatesAsync", nullptr},
    {61, "XStoreDownloadAndInstallPackageUpdatesResult", nullptr},
    {62, "XStoreDownloadAndInstallPackagesAsync", nullptr},
    {63, "XStoreDownloadAndInstallPackagesResultCount", nullptr},
    {64, "XStoreDownloadAndInstallPackagesResult", nullptr},
    {65, "XStoreQueryPackageIdentifier", nullptr},
    {66, "XStoreRegisterGameLicenseChanged", (void*)&XStoreRegisterGameLicenseChanged},
    {67, "XStoreUnregisterGameLicenseChanged", (void*)&XStoreUnregisterGameLicenseChanged},
    {68, "XStoreRegisterPackageLicenseLost", (void*)&XStoreRegisterPackageLicenseLost},
    {69, "XStoreUnregisterPackageLicenseLost", (void*)&XStoreUnregisterPackageLicenseLost},
    {70, "XStoreIsAvailabilityPurchasable", nullptr},
    {71, "XStoreAcquireLicenseForDurablesAsync", (void*)&XStoreAcquireLicenseForDurablesAsync},
    {72, "XStoreAcquireLicenseForDurablesResult", (void*)&XStoreAcquireLicenseForDurablesResult},
    {73, "XStoreShowAssociatedProductsUIAsync", nullptr},
    {74, "XStoreShowAssociatedProductsUIResult", nullptr},
    {75, "XStoreShowProductPageUIAsync", nullptr},
    {76, "XStoreShowProductPageUIResult", nullptr},
    {77, "XStoreQueryAssociatedProductsForStoreIdAsync", nullptr},
    {78, "XStoreQueryAssociatedProductsForStoreIdResult", nullptr},
    {79, "XStoreQueryPackageUpdatesAsync", nullptr},
    {80, "XStoreQueryPackageUpdatesResultCount", nullptr},
    {81, "XStoreQueryPackageUpdatesResult", nullptr},
    {82, "XStoreShowGiftingUIAsync", nullptr},
    {83, "XStoreShowGiftingUIResult", nullptr},
};
extern const RuntimeApi g_runtime_api_XStore =
    RUNTIME_API("XStore", &k_XStore_provider, k_XStore_iids, k_XStore_methods);
