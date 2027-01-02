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

struct StoreAddOnLicense {
    char sku_store_id[18];
    char in_app_offer_token[64];
    bool is_active;
    s64 expiration_date;
};

static_assert(sizeof(StoreAddOnLicense) == 96, "StoreAddOnLicense size mismatch");

enum StoreCanLicenseStatus : u32 {
    STORE_NOT_LICENSABLE_TO_USER = 0,
    STORE_LICENSABLE = 1,
};

struct StoreCanAcquireLicense {
    char licensable_sku[5];
    u32 status;
};

static_assert(sizeof(StoreCanAcquireLicense) == 12, "StoreCanAcquireLicense size mismatch");

enum StoreProductKind : u32 {
    STORE_PRODUCT_DURABLE = 2,
};

struct StorePrice {
    float base_price;
    float price;
    float recurrence_price;
    const char* currency_code;
    char formatted_base_price[16];
    char formatted_price[16];
    char formatted_recurrence_price[16];
    bool is_on_sale;
    s64 sale_end_date;
};

struct StoreSku {
    const char* sku_id;
    const char* title;
    const char* description;
    const char* language;
    StorePrice price;
    bool is_trial;
    bool is_in_user_collection;
    struct {
        s64 acquired_date;
        s64 start_date;
        s64 end_date;
        bool is_trial;
        u32 trial_time_remaining_seconds;
        u32 quantity;
        const char* campaign_id;
        const char* developer_offer_id;
    } collection_data;
    bool is_subscription;
    u32 subscription_info[5];
    struct {
        u32 count;
        void* items;
    } bundled_skus, images, videos, availabilities;
};

struct StoreProduct {
    const char* store_id;
    const char* title;
    const char* description;
    const char* language;
    const char* in_app_offer_token;
    const char* link_uri;
    u32 product_kind;
    StorePrice price;
    bool has_digital_download;
    bool is_in_user_collection;
    u32 keywords_count;
    const char** keywords;
    u32 skus_count;
    StoreSku* skus;
    u32 images_count;
    void* images;
    u32 videos_count;
    void* videos;
};

static_assert(sizeof(StorePrice) == 88, "StorePrice size mismatch");
static_assert(sizeof(StoreSku) == 272, "StoreSku size mismatch");
static_assert(sizeof(StoreProduct) == 208, "StoreProduct size mismatch");

typedef bool(CALLBACK* StoreProductCallback)(const StoreProduct* product, void* context);

// The full license's SKU, and when what never expires does: the end of the year 9999.
// NOTE: both are assumed from what the store usually reports; an installed package names neither.
static const char k_full_sku[] = "0010";
static const s64 k_never = 253402300799;

static void* const k_store_context = (void*)(uintptr_t)0x58535452ull;
static void* const k_add_ons_query = (void*)(uintptr_t)0x58535051ull;
static void* const k_empty_query = (void*)(uintptr_t)0x58535045ull;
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

// Whether a store product or package (the identifiers are the same here) can be licensed: the title and its
// installed add-ons can. Nothing is asked of the store.
static const char k_can_license_store_id_identity[] = "XStoreCanAcquireLicenseForStoreIdAsync";
static const char k_can_license_package_identity[] = "XStoreCanAcquireLicenseForPackageAsync";

static HRESULT CALLBACK can_license_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(StoreCanAcquireLicense));
        return S_OK;
    case XASYNC_OP_GET_RESULT: {
        StoreCanAcquireLicense* result = (StoreCanAcquireLicense*)data->buffer;
        memset(result, 0, sizeof(*result));
        if (data->context) {
            strcpy(result->licensable_sku, k_full_sku);
            result->status = STORE_LICENSABLE;
        }
        return S_OK;
    }
    default:
        return S_OK;
    }
}

static HRESULT can_license_begin(void* context, const char* id, XAsyncBlock* async, const char* identity) {
    if (!context || !id || !async)
        return E_INVALIDARG;
    const TitleInfo* owned = _stricmp(id, g_title.store_id) ? title_add_on(id) : &g_title;
    return XAsyncBegin(nullptr, async, (void*)owned, identity, identity, can_license_provider);
}

static HRESULT WINAPI XStoreCanAcquireLicenseForStoreIdAsync(RuntimeSelf, void* context, const char* store_id,
                                                             XAsyncBlock* async) {
    return can_license_begin(context, store_id, async, k_can_license_store_id_identity);
}

static HRESULT WINAPI XStoreCanAcquireLicenseForStoreIdResult(RuntimeSelf, XAsyncBlock* async,
                                                              StoreCanAcquireLicense* result) {
    if (!result)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_can_license_store_id_identity, sizeof(*result), result, nullptr);
}

static HRESULT WINAPI XStoreCanAcquireLicenseForPackageAsync(RuntimeSelf, void* context,
                                                             const char* package_identifier,
                                                             XAsyncBlock* async) {
    return can_license_begin(context, package_identifier, async, k_can_license_package_identity);
}

static HRESULT WINAPI XStoreCanAcquireLicenseForPackageResult(RuntimeSelf, XAsyncBlock* async,
                                                              StoreCanAcquireLicense* result) {
    if (!result)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_can_license_package_identity, sizeof(*result), result, nullptr);
}

// The products the user owns and those the store has for the title: the installed add-ons, on one page.
// NOTE: add-ons that aren't installed are in the store's catalogue on the console, but unknown here.
static const char k_associated_products_identity[] = "XStoreQueryAssociatedProductsAsync";
static const char k_entitled_products_identity[] = "XStoreQueryEntitledProductsAsync";

static HRESULT CALLBACK products_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(void*));
        return S_OK;
    case XASYNC_OP_GET_RESULT:
        *(void**)data->buffer = data->context;
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT products_begin(void* context, u32 product_kinds, XAsyncBlock* async, const char* identity) {
    if (!context || !async)
        return E_INVALIDARG;
    void* query = product_kinds & STORE_PRODUCT_DURABLE ? k_add_ons_query : k_empty_query;
    return XAsyncBegin(nullptr, async, query, identity, identity, products_provider);
}

static HRESULT WINAPI XStoreQueryAssociatedProductsAsync(RuntimeSelf, void* context, u32 product_kinds,
                                                         u32 max_items_per_page, XAsyncBlock* async) {
    (void)max_items_per_page;
    return products_begin(context, product_kinds, async, k_associated_products_identity);
}

static HRESULT WINAPI XStoreQueryAssociatedProductsResult(RuntimeSelf, XAsyncBlock* async, void** query) {
    if (!query)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_associated_products_identity, sizeof(void*), query, nullptr);
}

static HRESULT WINAPI XStoreQueryEntitledProductsAsync(RuntimeSelf, void* context, u32 product_kinds,
                                                       u32 max_items_per_page, XAsyncBlock* async) {
    (void)max_items_per_page;
    return products_begin(context, product_kinds, async, k_entitled_products_identity);
}

static HRESULT WINAPI XStoreQueryEntitledProductsResult(RuntimeSelf, XAsyncBlock* async, void** query) {
    if (!query)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_entitled_products_identity, sizeof(void*), query, nullptr);
}

static HRESULT WINAPI XStoreEnumerateProductsQuery(RuntimeSelf, void* query, void* context,
                                                   StoreProductCallback callback) {
    if (!query || !callback)
        return E_INVALIDARG;
    for (u32 i = 0; query == k_add_ons_query && i < g_add_ons.count; i++) {
        const TitleInfo& add_on = g_add_ons[i];
        char name[ARRAY_COUNT(add_on.display_name) * 3];
        WideCharToMultiByte(CP_UTF8, 0, add_on.display_name, -1, name, (int)sizeof(name), nullptr, nullptr);
        StoreSku sku = {};
        sku.sku_id = k_full_sku;
        sku.title = name;
        sku.description = add_on.description;
        sku.language = "";
        sku.price.currency_code = "";
        sku.is_in_user_collection = true;
        sku.collection_data.end_date = k_never;
        sku.collection_data.quantity = 1;
        sku.collection_data.campaign_id = "";
        sku.collection_data.developer_offer_id = "";
        StoreProduct product = {};
        product.store_id = add_on.store_id;
        product.title = name;
        product.description = add_on.description;
        product.language = "";
        product.in_app_offer_token = "";
        product.link_uri = "";
        product.product_kind = STORE_PRODUCT_DURABLE;
        product.price.currency_code = "";
        product.has_digital_download = true;
        product.is_in_user_collection = true;
        product.skus_count = 1;
        product.skus = &sku;
        if (!callback(&product, context))
            break;
    }
    return S_OK;
}

static bool WINAPI XStoreProductsQueryHasMorePages(RuntimeSelf, void* query) {
    (void)query;
    return false;
}

static void WINAPI XStoreCloseProductsQueryHandle(RuntimeSelf, void* query) {
    (void)query;
}

// NOTE: the console lists only durables without a package here. Installed add-ons are listed too, for titles
// that look for their licenses this way.
static const char k_addon_licenses_identity[] = "XStoreQueryAddOnLicensesAsync";

static HRESULT CALLBACK addon_licenses_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, g_add_ons.count * sizeof(StoreAddOnLicense));
        return S_OK;
    case XASYNC_OP_GET_RESULT: {
        StoreAddOnLicense* licenses = (StoreAddOnLicense*)data->buffer;
        memset(licenses, 0, g_add_ons.count * sizeof(*licenses));
        for (u32 i = 0; i < g_add_ons.count; i++) {
            // NOTE: the offer token is the title's own name for an add-on, known only to the store: left
            // empty.
            snprintf(licenses[i].sku_store_id, sizeof(licenses[i].sku_store_id), "%.12s/%s",
                     g_add_ons[i].store_id, k_full_sku);
            licenses[i].is_active = true;
            licenses[i].expiration_date = k_never;
        }
        return S_OK;
    }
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
    usize size;
    HRESULT hr = XAsyncGetResultSize(nullptr, async, &size);
    if (FAILED(hr))
        return hr;
    *count = (u32)(size / sizeof(StoreAddOnLicense));
    return S_OK;
}

static HRESULT WINAPI XStoreQueryAddOnLicensesResult(RuntimeSelf, XAsyncBlock* async, u32 count,
                                                     StoreAddOnLicense* licenses) {
    if (count && !licenses)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_addon_licenses_identity, count * sizeof(*licenses), licenses,
                           nullptr);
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
    {5, "XStoreQueryAssociatedProductsAsync", (void*)&XStoreQueryAssociatedProductsAsync},
    {6, "XStoreQueryAssociatedProductsResult", (void*)&XStoreQueryAssociatedProductsResult},
    {7, "XStoreQueryProductsAsync", nullptr},
    {8, "XStoreQueryProductsResult", nullptr},
    {9, "XStoreQueryEntitledProductsAsync", (void*)&XStoreQueryEntitledProductsAsync},
    {10, "XStoreQueryEntitledProductsResult", (void*)&XStoreQueryEntitledProductsResult},
    {11, "XStoreQueryProductForCurrentGameAsync", nullptr},
    {12, "XStoreQueryProductForCurrentGameResult", nullptr},
    {13, "XStoreQueryProductForPackageAsync", nullptr},
    {14, "XStoreQueryProductForPackageResult", nullptr},
    {15, "XStoreEnumerateProductsQuery", (void*)&XStoreEnumerateProductsQuery},
    {16, "XStoreProductsQueryHasMorePages", (void*)&XStoreProductsQueryHasMorePages},
    {17, "XStoreProductsQueryNextPageAsync", nullptr},
    {18, "XStoreProductsQueryNextPageResult", nullptr},
    {19, "XStoreCloseProductsQueryHandle", (void*)&XStoreCloseProductsQueryHandle},
    {20, "XStoreAcquireLicenseForPackageAsync", (void*)&XStoreAcquireLicenseForPackageAsync},
    {21, "XStoreAcquireLicenseForPackageResult", (void*)&XStoreAcquireLicenseForPackageResult},
    {22, "XStoreIsLicenseValid", (void*)&XStoreIsLicenseValid},
    {23, "XStoreCloseLicenseHandle", (void*)&XStoreCloseLicenseHandle},
    {24, "XStoreCanAcquireLicenseForStoreIdAsync", (void*)&XStoreCanAcquireLicenseForStoreIdAsync},
    {25, "XStoreCanAcquireLicenseForStoreIdResult", (void*)&XStoreCanAcquireLicenseForStoreIdResult},
    {26, "XStoreCanAcquireLicenseForPackageAsync", (void*)&XStoreCanAcquireLicenseForPackageAsync},
    {27, "XStoreCanAcquireLicenseForPackageResult", (void*)&XStoreCanAcquireLicenseForPackageResult},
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
