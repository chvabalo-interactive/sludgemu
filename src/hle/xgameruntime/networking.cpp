// Endpoint policy and certificate verification belong to the authorized host title, not
// to the browser account. Never substitute the launcher's own service policy.
#include <winsock2.h>
#include <ws2ipdef.h>
#include <iphlpapi.h>
#include <winhttp.h>

#include "common/log.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/live.h"
#include "hle/xgameruntime/user.h"

LocalPlay g_local_play;

static bool read_number(const char* key, u32& value) {
    char text[6];
    SetLastError(ERROR_SUCCESS);
    DWORD n = GetEnvironmentVariableA(key, text, sizeof(text));
    if (!n)
        return GetLastError() == ERROR_ENVVAR_NOT_FOUND;
    if (n >= sizeof(text))
        return false;
    value = 0;
    for (DWORD i = 0; i < n; ++i) {
        if (text[i] < '0' || text[i] > '9')
            return false;
        value = value * 10 + (text[i] - '0');
    }
    return true;
}

bool local_play_configure(u32 players, u32 port, bool kbm) {
    if (!players) {
        players = 1;
        if (!read_number("SLUDGE_LOCAL_PLAYERS", players) || !read_number("SLUDGE_LAN_PORT", port))
            return false;
    }
    if (!players || players > 4 || (port && port < 1024) || port > 65535)
        return false;
    // Native GDK sessions own user selection. Do not mix local guest handles with native users.
    g_local_play = {g_account.native_session() ? 1u : players, (u16)port, kbm};
    return true;
}

static INIT_ONCE network_once = INIT_ONCE_STATIC_INIT;
static LocalNetwork network;
static HRESULT network_status;

static BOOL CALLBACK load_network(INIT_ONCE*, void*, void**) {
    HMODULE module = LoadLibraryExW(L"sludgemu_account.dll", nullptr,
                                    LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module) {
        DWORD error = GetLastError();
        network_status = error == ERROR_MOD_NOT_FOUND ? E_NOTIMPL : HRESULT_FROM_WIN32(error);
        return TRUE;
    }
    auto init = (NetworkInit)GetProcAddress(module, "sludge_local_network");
    network_status = init ? init(&network, sizeof(network)) : HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
    if (FAILED(network_status))
        FreeLibrary(module);
    return TRUE;
}

// Once: every XNetworking query that needs the host side fails the same way after this.
static BOOL CALLBACK load_network_logged(INIT_ONCE* once, void* parameter, void** context) {
    load_network(once, parameter, context);
    if (network_status == E_NOTIMPL)
        LOG_W("xgr", "XNetworking: sludgemu_account.dll is not installed; ports, settings and statistics "
                     "are unavailable");
    else if (FAILED(network_status))
        LOG_W("xgr", "XNetworking: the local network host failed to start (0x%08lx); ports, settings and "
                     "statistics are unavailable", (unsigned long)network_status);
    return TRUE;
}

HRESULT local_network(const LocalNetwork** api) {
    InitOnceExecuteOnce(&network_once, load_network_logged, nullptr, nullptr);
    *api = &network;
    return network_status;
}

// Without the provider. Levels and costs have the console's values.
NetworkHint host_connectivity() {
    NL_NETWORK_CONNECTIVITY_HINT host;
    if (GetNetworkConnectivityHint(&host) != NO_ERROR)
        return offline_hint;
    return {(u32)host.ConnectivityLevel,     (u32)host.ConnectivityCost, IF_TYPE_ETHERNET_CSMACD, true,
            (bool)host.ApproachingDataLimit, (bool)host.OverDataLimit,   (bool)host.Roaming};
}

static HRESULT preferred_port(u16* port) {
    if (!port)
        return E_INVALIDARG;
    if (g_local_play.port) {
        *port = g_local_play.port;
        return S_OK;
    }
    const LocalNetwork* api;
    HRESULT hr = local_network(&api);
    return FAILED(hr) ? hr : api->port(port);
}

static HRESULT WINAPI query_port(RuntimeSelf, u16* port) {
    return preferred_port(port);
}

static HRESULT WINAPI query_port_async(RuntimeSelf, XAsyncBlock* block) {
    return async_query_u16(block, preferred_port);
}

static HRESULT WINAPI port_result(RuntimeSelf, XAsyncBlock* block, u16* port) {
    if (!port)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, block, (void*)&preferred_port, sizeof(*port), port, nullptr);
}

static HRESULT WINAPI watch_port(RuntimeSelf, TaskQueue* queue, void* context, PortChanged* callback, u64* token) {
    return port_subscribe(queue, context, callback, token);
}

static bool WINAPI unwatch_port(RuntimeSelf, u64 token, bool wait) {
    return port_unsubscribe(token, wait);
}

static HRESULT WINAPI query_setting(RuntimeSelf, u32 key, u64* value) {
    if (!value || key > 2)
        return E_INVALIDARG;
    const LocalNetwork* api;
    HRESULT hr = local_network(&api);
    return FAILED(hr) ? hr : api->query(key, value);
}

static HRESULT WINAPI set_setting(RuntimeSelf, u32 key, u64 value) {
    if (key > 2)
        return E_INVALIDARG;
    const LocalNetwork* api;
    HRESULT hr = local_network(&api);
    return FAILED(hr) ? hr : api->set(key, value);
}

static HRESULT WINAPI query_statistics(RuntimeSelf, u32 key, void* buffer) {
    if (!buffer || key > 2)
        return E_INVALIDARG;
    const LocalNetwork* api;
    HRESULT hr = local_network(&api);
    return FAILED(hr) ? hr : api->statistics(key, buffer);
}

struct SecurityInformation {
    u32 protocols; // WINHTTP_FLAG_SECURE_PROTOCOL_*
    usize thumbprint_count;
    void* thumbprints;
};

// The local service needs no certificate; titles still configure their session from the protocols.
static HRESULT CALLBACK live_security_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(SecurityInformation));
        break;
    case XASYNC_OP_GET_RESULT:
        *(SecurityInformation*)data->buffer = {WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2, 0, nullptr};
        break;
    default:
        break;
    }
    return S_OK;
}

template <typename Char>
static HRESULT WINAPI query_security(RuntimeSelf, const Char* url, XAsyncBlock* block) {
    if (!url || !*url || !block)
        return E_INVALIDARG;
    if (!g_account.native_session()) {
        if (live_url(url))
            return XAsyncBegin(nullptr, block, nullptr, (void*)&query_security<Char>,
                               "XNetworkingQuerySecurityInformationForUrlAsync", live_security_provider);
        LOG_W_ONCE("xgr", "XNetworkingQuerySecurityInformationForUrl: needs Xbox sign-in; refused offline");
        return HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE);
    }
    auto call = sizeof(Char) == 1 ? AccountCall::Security : AccountCall::SecurityWide;
    return async_begin_account(block, (void*)&query_security<Char>, {call, 0, 0, nullptr, url});
}

template <typename Char>
static HRESULT WINAPI security_result(RuntimeSelf, XAsyncBlock* block, usize size, usize* used,
                                      u8* buffer, void** info) {
    if (!g_account.native_session()) {
        if (!info || (size && !buffer))
            return E_INVALIDARG;
        HRESULT hr = XAsyncGetResult(nullptr, block, (void*)&query_security<Char>, size, buffer, used);
        *info = SUCCEEDED(hr) ? buffer : nullptr;
        return hr;
    }
    return async_account_result(block, (void*)&query_security<Char>, size, buffer, used, info);
}

static HRESULT WINAPI verify_certificate(RuntimeSelf, void* request, const void* info) {
    if (!request || !info)
        return E_INVALIDARG;
    if (live_is_local_request(request))
        return S_OK;
    if (!g_account.native_session()) {
        LOG_W_ONCE("xgr", "XNetworkingVerifyServerCertificate: needs Xbox sign-in; refused offline");
        return HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE);
    }
    return g_account.native.verify_certificate(request, info);
}

static HRESULT WINAPI get_connectivity(RuntimeSelf, NetworkHint* hint) {
    if (!hint)
        return E_INVALIDARG;
    // Device reachability is independent of Xbox sign-in. It grants no service privileges.
    const LocalNetwork* api;
    HRESULT hr = local_network(&api);
    if (SUCCEEDED(hr))
        return api->connectivity(hint);
    if (hr != E_NOTIMPL)
        return hr;
    *hint = host_connectivity();
    return S_OK;
}

static HRESULT WINAPI watch_connectivity(RuntimeSelf, TaskQueue* queue, void* context,
                                         NetworkChanged* callback, u64* token) {
    return network_subscribe(queue, context, callback, token);
}

static bool WINAPI unwatch_connectivity(RuntimeSelf, u64 token, bool wait) {
    return network_unsubscribe(token, wait);
}

static const GUID k_XNetworking_provider = {
    0x37e56907, 0x2f10, 0x41e8, {0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a}};
static const GUID k_XNetworking_iids[] = {
    k_XNetworking_provider, // base interface, through the connectivity methods
    {0xbf2346b2, 0x39af, 0x4658, {0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3}},
};
static const RuntimeMethod k_XNetworking_methods[] = {
    {3, "XNetworkingQueryPreferredLocalUdpMultiplayerPort", (void*)&query_port},
    {4, "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsync", (void*)&query_port_async},
    {5, "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult", (void*)&port_result},
    {6, "XNetworkingRegisterPreferredLocalUdpMultiplayerPortChanged", (void*)&watch_port},
    {7, "XNetworkingUnregisterPreferredLocalUdpMultiplayerPortChanged", (void*)&unwatch_port},
    {8, "XNetworkingQuerySecurityInformationForUrlAsync", (void*)&query_security<char>},
    {9, "XNetworkingQuerySecurityInformationForUrlAsyncResultSize", (void*)&XAsyncGetResultSize},
    {10, "XNetworkingQuerySecurityInformationForUrlAsyncResult", (void*)&security_result<char>},
    {11, "XNetworkingQuerySecurityInformationForUrlUtf16Async", (void*)&query_security<wchar_t>},
    {12, "XNetworkingQuerySecurityInformationForUrlUtf16AsyncResultSize", (void*)&XAsyncGetResultSize},
    {13, "XNetworkingQuerySecurityInformationForUrlUtf16AsyncResult", (void*)&security_result<wchar_t>},
    {14, "XNetworkingVerifyServerCertificate", (void*)&verify_certificate},
    {15, "XNetworkingGetConnectivityHint", (void*)&get_connectivity},
    {16, "XNetworkingRegisterConnectivityHintChanged", (void*)&watch_connectivity},
    {17, "XNetworkingUnregisterConnectivityHintChanged", (void*)&unwatch_connectivity},
    {18, "XNetworkingQueryConfigurationSetting", (void*)&query_setting},
    {19, "XNetworkingSetConfigurationSetting", (void*)&set_setting},
    {20, "XNetworkingQueryStatistics", (void*)&query_statistics},
};
extern const RuntimeApi g_runtime_api_XNetworking =
    RUNTIME_API("XNetworking", &k_XNetworking_provider, k_XNetworking_iids, k_XNetworking_methods);
