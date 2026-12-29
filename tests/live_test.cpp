// The local Xbox Live service (hle/xgameruntime/live), reached as titles reach it: the token first, then
// WinHTTP through the functions their imports are bound to.

#include <windows.h>
#include <winhttp.h>
#include <filesystem>
#include <nlohmann/json.hpp>

#include "hle/hle.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/live.h"
#include "hle/xgameruntime/user.h"
#include "runtime_test.h"
#include "test.h"

extern const RuntimeApi g_runtime_api_XNetworking;

using Json = nlohmann::json;

static HINTERNET open(HINTERNET session, const wchar_t* host, const wchar_t* verb, const wchar_t* path,
                      HINTERNET* connection) {
    auto connect = (decltype(&WinHttpConnect))g_live_overrides[0].fn;
    auto request = (decltype(&WinHttpOpenRequest))g_live_overrides[1].fn;
    *connection = connect(session, host, INTERNET_DEFAULT_HTTPS_PORT, 0);
    return request(*connection, verb, path, nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE);
}

static u32 call(HINTERNET session, const wchar_t* host, const wchar_t* verb, const wchar_t* path,
                std::string body, Json& out) {
    HINTERNET connection, request = open(session, host, verb, path, &connection);
    DWORD status = 0, size = sizeof(status), read = 0;
    char text[8192];
    CHECK(live_is_local_request(request));
    using Verify = HRESULT(WINAPI*)(RuntimeSelf, void*, const void*);
    CHECK(runtime_method<Verify>(g_runtime_api_XNetworking, 14)(nullptr, request, &status) == S_OK);
    CHECK(WinHttpSendRequest(request, nullptr, 0, body.data(), (DWORD)body.size(), (DWORD)body.size(), 0) &&
          WinHttpReceiveResponse(request, nullptr) &&
          WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr,
                              &status, &size, nullptr) &&
          WinHttpReadData(request, text, sizeof(text), &read));
    out = Json::parse(text, text + read, nullptr, false);
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connection);
    return status;
}

struct Blob {
    u32 status;
    std::string body, tag;
};

static Blob storage(HINTERNET session, const wchar_t* verb, const std::string& path, std::string body = {},
                    const wchar_t* headers = L"") {
    HINTERNET connection;
    HINTERNET request = open(session, L"titlestorage.xboxlive.com", verb,
                             std::wstring(path.begin(), path.end()).c_str(), &connection);
    DWORD size = sizeof(DWORD), read = 0;
    char text[8192];
    wchar_t tag[64] = {};
    Blob out = {};
    CHECK(WinHttpSendRequest(request, headers, (DWORD)-1, body.data(), (DWORD)body.size(), (DWORD)body.size(),
                             0) &&
          WinHttpReceiveResponse(request, nullptr) &&
          WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr,
                              &out.status, &size, nullptr) &&
          WinHttpReadData(request, text, sizeof(text), &read));
    out.body.assign(text, read);
    size = sizeof(tag);
    if (WinHttpQueryHeaders(request, WINHTTP_QUERY_ETAG, nullptr, tag, &size, nullptr))
        for (const wchar_t* c = tag; *c; c++)
            out.tag += (char)*c;
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connection);
    return out;
}

static void test_title_storage(HINTERNET session) {
    wchar_t temp[MAX_PATH], old[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", old, MAX_PATH);
    GetTempPathW(MAX_PATH, temp);
    std::wstring data = std::wstring(temp) + L"sludgemu-storage-" + std::to_wstring(GetCurrentProcessId());
    CHECK(CreateDirectoryW(data.c_str(), nullptr) && SetEnvironmentVariableW(L"LOCALAPPDATA", data.c_str()));
    const std::string scope =
        "/universalplatform/users/xuid(" + std::to_string(LOCAL_USER_XUID) + ")/scids/a";
    const std::string blob = scope + "/data/dir/one.bin,binary";

    CHECK(storage(session, L"GET", blob).status == 404);
    // Two blocks: nothing is there before the last, and a block out of place is refused.
    Blob part = storage(session, L"PUT", blob + "?finalBlock=false", std::string("ab\0\n", 4));
    CHECK(part.status == 200 && Json::parse(part.body)["continuationToken"] == "4");
    CHECK(storage(session, L"PUT", blob + "?continuationToken=9&finalBlock=false", "bad").status == 400);
    CHECK(storage(session, L"GET", blob).status == 404);
    Blob put =
        storage(session, L"PUT",
                blob + "?clientFileTime=Tue%2C%2013%20Aug%202019%2009%3A01%3A23%20GMT&displayName=A%20b"
                       "&continuationToken=4&finalBlock=true",
                "cd");
    CHECK(put.status == 200 && !put.tag.empty());
    CHECK(storage(session, L"PUT", blob + "?continuationToken=9&finalBlock=true", "x").status == 400);
    Blob got = storage(session, L"GET", blob);
    CHECK(got.status == 200 && got.body == std::string("ab\0\ncd", 6) && got.tag == put.tag);
    got = storage(session, L"GET", blob, {}, L"Range: bytes=4-99");
    CHECK(got.status == 206 && got.body == "cd");
    CHECK(storage(session, L"GET", blob, {}, L"Range: bytes=6-9").status == 416);

    std::wstring tag(put.tag.begin(), put.tag.end());
    CHECK(storage(session, L"GET", blob, {}, (L"If-None-Match: " + tag).c_str()).status == 304);
    CHECK(storage(session, L"PUT", blob, "new", L"If-Match: \"other\"").status == 412);
    CHECK(storage(session, L"PUT", scope + "/data/two,json", "{}").status == 200);
    Json list = Json::parse(storage(session, L"GET", scope + "/data?maxItems=1").body);
    CHECK(list["blobs"].size() == 1 && list["blobs"][0]["fileName"] == "dir/one.bin,binary" &&
          list["blobs"][0]["displayName"] == "A b" && list["blobs"][0]["size"] == 6 &&
          list["blobs"][0]["clientFileTime"] == "2019-08-13T09:01:23Z");
    std::string next = list["pagingInfo"]["continuationToken"];
    list = Json::parse(storage(session, L"GET", scope + "/data?maxItems=1&continuationToken=" + next).body);
    CHECK(list["blobs"].size() == 1 && list["blobs"][0]["fileName"] == "two,json" &&
          list["pagingInfo"]["continuationToken"].is_null());
    CHECK(Json::parse(storage(session, L"GET", scope + "/data/dir").body)["blobs"].size() == 1);
    CHECK(Json::parse(storage(session, L"GET", scope).body)["quotaInfo"]["usedBytes"] == 8);

    // The title directory remains the same after a profile change; existing blobs must not leak.
    u64 previous = g_account.local_xuid;
    g_account.local_xuid = 5;
    CHECK(storage(session, L"GET", scope).status == 403);
    CHECK(storage(session, L"GET", scope + "/data").status == 403);
    CHECK(storage(session, L"GET", blob).status == 403);
    g_account.local_xuid = previous;
    CHECK(storage(session, L"GET", blob).status == 200);
    CHECK(storage(session, L"PUT", "/global/scids/a/data/x,binary", "x").status == 403);
    CHECK(storage(session, L"PUT", "/universalplatform/users/xuid(5)/scids/a/data/x,binary", "x").status ==
          403);
    CHECK(storage(session, L"DELETE", blob, {}, (L"If-Match: " + tag).c_str()).status == 200);
    CHECK(storage(session, L"DELETE", blob).status == 404);
    CHECK(SetEnvironmentVariableW(L"LOCALAPPDATA", n ? old : nullptr));
    std::error_code error;
    std::filesystem::remove_all(data, error);
}

static void test_activity(HINTERNET session) {
    HINTERNET connection, request = open(session, L"rta.xboxlive.com", L"GET", L"/connect", &connection);
    CHECK(WinHttpSetOption(request, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, nullptr, 0));
    CHECK(WinHttpSendRequest(request, L"Sec-WebSocket-Protocol: rta.xboxlive.com.V2", (DWORD)-1, nullptr, 0,
                             0, 0) &&
          WinHttpReceiveResponse(request, nullptr));
    HINTERNET socket = WinHttpWebSocketCompleteUpgrade(request, 0);
    CHECK(socket != nullptr);
    if (socket) {
        // Long enough for the 16-bit frame length.
        std::string subscribe =
            R"([1,7,"https://sessiondirectory.xboxlive.com/connections/)" + std::string(200, 'x') + "\"]";
        CHECK(!WinHttpWebSocketSend(socket, WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE, subscribe.data(),
                                    (DWORD)subscribe.size()));
        char text[1024];
        DWORD read = 0;
        WINHTTP_WEB_SOCKET_BUFFER_TYPE type;
        CHECK(!WinHttpWebSocketReceive(socket, text, sizeof(text), &read, &type));
        Json reply = Json::parse(text, text + read, nullptr, false);
        CHECK(reply.is_array() && reply.size() == 5 && reply[0] == 1 && reply[1] == 7 && reply[2] == 0 &&
              reply[4].contains("ConnectionId"));
        CHECK(!WinHttpWebSocketClose(socket, WINHTTP_WEB_SOCKET_SUCCESS_CLOSE_STATUS, nullptr, 0));
        WinHttpCloseHandle(socket);
    }
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connection);
}

// Resolve the same hooks that guest imports use, rather than only testing the listener.
template <typename Fn> static Fn hook(const char* name) {
    auto fn = host_override<Fn>(g_live_overrides, g_live_override_count, name);
    CHECK(fn != nullptr);
    return fn;
}

static void test_route_policy() {
    auto open_session = hook<decltype(&WinHttpOpen)>("WinHttpOpen");
    auto connect = hook<decltype(&WinHttpConnect)>("WinHttpConnect");
    auto request = hook<decltype(&WinHttpOpenRequest)>("WinHttpOpenRequest");
    auto set = hook<decltype(&WinHttpSetOption)>("WinHttpSetOption");
    auto send = hook<decltype(&WinHttpSendRequest)>("WinHttpSendRequest");
    auto close = hook<decltype(&WinHttpCloseHandle)>("WinHttpCloseHandle");
    if (!open_session || !connect || !request || !set || !send || !close)
        return;

    // An explicit session proxy and later per-request proxy settings must not receive the
    // loopback key or body. The configured proxy below is deliberately local and unusable.
    HINTERNET session = open_session(L"test", WINHTTP_ACCESS_TYPE_NAMED_PROXY, L"127.0.0.1:1", nullptr, 0);
    CHECK(session != nullptr);
    if (!session)
        return;
    HINTERNET c = connect(session, L"PROFILE.XBOXLIVE.COM.", INTERNET_DEFAULT_HTTPS_PORT, 0);
    HINTERNET r = request(c, L"GET", L"/users/me/profile/settings", nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE);
    CHECK(c && r && live_is_local_request(r));
    if (r) {
        WINHTTP_PROXY_INFO proxy = {WINHTTP_ACCESS_TYPE_NAMED_PROXY, (LPWSTR)L"127.0.0.1:1", nullptr};
        DWORD redirect = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        CHECK(set(r, WINHTTP_OPTION_PROXY, &proxy, sizeof(proxy)));
        CHECK(set(r, WINHTTP_OPTION_REDIRECT_POLICY, &redirect, sizeof(redirect)));
        DWORD n = sizeof(redirect);
        CHECK(WinHttpQueryOption(r, WINHTTP_OPTION_REDIRECT_POLICY, &redirect, &n) &&
              redirect == WINHTTP_OPTION_REDIRECT_POLICY_NEVER);
        DWORD status = 0;
        n = sizeof(status);
        CHECK(send(r, nullptr, 0, nullptr, 0, 0, 0) && WinHttpReceiveResponse(r, nullptr) &&
              WinHttpQueryHeaders(r, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr,
                                  &status, &n, nullptr) && status == 200);
        close(r);
    }
    if (c)
        close(c);

    // An unsupported service address is refused; never pass it to the real host.
    HINTERNET refused = connect(session, L"xboxlive.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    CHECK(!refused && GetLastError() == ERROR_WINHTTP_CANNOT_CONNECT);
    if (refused)
        close(refused);

    c = connect(session, L"profile.xboxlive.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    r = request(c, L"GET", L"/users/me/profile/settings", nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE);
    CHECK(c && r);
    HINTERNET activity_connection =
        connect(session, L"rta.xboxlive.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    HINTERNET activity = request(activity_connection, L"GET", L"/connect", nullptr, nullptr, nullptr,
                                 WINHTTP_FLAG_SECURE);
    HINTERNET socket = nullptr;
    CHECK(activity && set(activity, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, nullptr, 0));
    if (activity && send(activity, nullptr, 0, nullptr, 0, 0, 0) && WinHttpReceiveResponse(activity, nullptr))
        socket = WinHttpWebSocketCompleteUpgrade(activity, 0);
    CHECK(socket != nullptr);

    // Sign-out revokes already-created requests and interrupts an idle activity WebSocket, even
    // if the guest retains the old handles.
    InterlockedExchange(&g_account.state, 2);
    live_sign_out();
    CHECK(!live_url("https://profile.xboxlive.com/users/me"));
    CHECK(!live_is_local_request(r));
    if (r) {
        CHECK(!send(r, nullptr, 0, nullptr, 0, 0, 0) && GetLastError() == ERROR_ACCESS_DENIED);
        close(r);
    }
    refused = request(c, L"GET", L"/", nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE);
    CHECK(!refused && GetLastError() == ERROR_ACCESS_DENIED);
    if (refused)
        close(refused);
    refused = connect(session, L"title.playfabapi.com", INTERNET_DEFAULT_HTTPS_PORT, 0);
    CHECK(!refused && GetLastError() == ERROR_WINHTTP_CANNOT_CONNECT);
    if (refused)
        close(refused);
    LiveResponse answer;
    CHECK(live_request({"GET", "https://profile.xboxlive.com/users/me/profile/settings"}, answer) == 401);
    CHECK(live_activity_message(R"([1,7,"https://rta.xboxlive.com/resource"])").empty());
    if (socket) {
        char data[32];
        DWORD read = 0;
        WINHTTP_WEB_SOCKET_BUFFER_TYPE type = {};
        DWORD err = WinHttpWebSocketReceive(socket, data, sizeof(data), &read, &type);
        CHECK(err != NO_ERROR || type == WINHTTP_WEB_SOCKET_CLOSE_BUFFER_TYPE);
        close(socket);
    }
    if (activity)
        close(activity);
    if (activity_connection)
        close(activity_connection);
    if (c)
        close(c);
    close(session);
    InterlockedExchange(&g_account.state, 0);
}

// The console's HTTP library opens its sessions with secure defaults.
static void test_secure_session() {
    auto open_session = hook<decltype(&WinHttpOpen)>("WinHttpOpen");
    auto connect = hook<decltype(&WinHttpConnect)>("WinHttpConnect");
    auto open_request = hook<decltype(&WinHttpOpenRequest)>("WinHttpOpenRequest");
    auto set = hook<decltype(&WinHttpSetOption)>("WinHttpSetOption");
    auto send = hook<decltype(&WinHttpSendRequest)>("WinHttpSendRequest");
    auto close = hook<decltype(&WinHttpCloseHandle)>("WinHttpCloseHandle");
    if (!open_session || !connect || !open_request || !set || !send || !close)
        return;
    HINTERNET session =
        open_session(L"test", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, WINHTTP_FLAG_SECURE_DEFAULTS);
    CHECK(session != nullptr);
    if (!session)
        return;
    // The local HTTP exception does not weaken other requests on the same session.
    DWORD insecure = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1;
    CHECK(!set(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &insecure, sizeof(insecure)) &&
          GetLastError() == ERROR_ACCESS_DENIED);
    DWORD fallback = TRUE;
    CHECK(!set(session, WINHTTP_OPTION_TLS_PROTOCOL_INSECURE_FALLBACK, &fallback, sizeof(fallback)) &&
          GetLastError() == ERROR_ACCESS_DENIED);
    HINTERNET external = connect(session, L"example.invalid", INTERNET_DEFAULT_HTTPS_PORT, 0);
    HINTERNET denied = open_request(external, L"GET", L"/", nullptr, nullptr, nullptr, 0);
    CHECK(external && !denied && GetLastError() == ERROR_ACCESS_DENIED);
    if (denied)
        close(denied);
    HINTERNET https = open_request(external, L"GET", L"/", nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE);
    CHECK(https && !live_is_local_request(https));
    if (https) {
        DWORD redirect = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        CHECK(!set(https, WINHTTP_OPTION_REDIRECT_POLICY, &redirect, sizeof(redirect)) &&
              GetLastError() == ERROR_ACCESS_DENIED);
        close(https); // deliberately no network request
    }
    if (external)
        close(external);

    HINTERNET connection, request = open(session, L"profile.xboxlive.com", L"GET", L"/", &connection);
    CHECK(connection && request && live_is_local_request(request));
    if (!request) {
        if (connection)
            close(connection);
        close(session);
        return;
    }
    static HANDLE done;
    static DWORD outcome;
    done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto on_status = [](HINTERNET, DWORD_PTR, DWORD status, void*, DWORD) {
        outcome = status;
        SetEvent(done);
    };
    WinHttpSetStatusCallback(request, on_status,
                             WINHTTP_CALLBACK_FLAG_SENDREQUEST_COMPLETE |
                                 WINHTTP_CALLBACK_FLAG_REQUEST_ERROR | WINHTTP_CALLBACK_FLAG_HANDLES,
                             0);
    CHECK(send(request, nullptr, 0, nullptr, 0, 0, 0));
    CHECK(WaitForSingleObject(done, 5000) == WAIT_OBJECT_0 &&
          outcome == WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE);
    close(request);
    CHECK(WaitForSingleObject(done, 5000) == WAIT_OBJECT_0); // the last callback, before done goes away
    close(connection);
    close(session);
    CloseHandle(done);
}

void test_live() {
    test_secure_session();
    test_route_policy();
    CHECK(live_url("https://profile.xboxlive.com/users/me") && live_url(L"wss://rta.xboxlive.com/connect"));
    // Nothing outside the service's own hosts, and nothing unencrypted.
    CHECK(!live_url("https://example.invalid/profile.xboxlive.com") && !live_url("https://xboxlive.com/"));
    CHECK(!live_url("https://profile.xboxlive.com.example.invalid/") && !live_url("http://a.xboxlive.com/"));
    CHECK(!live_url("https://profile.xboxlive.com:443@example.invalid/"));
    CHECK(live_url("HTTPS://PROFILE.XBOXLIVE.COM./users/me"));

    HINTERNET session = WinHttpOpen(L"test", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    CHECK(session != nullptr);
    const std::string me = std::to_string(LOCAL_USER_XUID);
    Json out;
    CHECK(call(session, L"profile.xboxlive.com", L"POST", L"/users/batch/profile/settings",
               Json{{"userIds", {me, "1"}}, {"settings", {"Gamertag"}}}.dump(), out) == 200);
    CHECK(out["profileUsers"].size() == 1 && out["profileUsers"][0]["id"] == me &&
          out["profileUsers"][0]["settings"].is_array());
    CHECK(call(session, L"social.xboxlive.com", L"GET", L"/users/xuid(1)/people?view=All", "", out) == 200);
    CHECK(out["totalCount"] == 0 && out["people"].is_array());
    CHECK(call(session, L"peoplehub.xboxlive.com", L"POST", L"/users/xuid(1)/people/batch/decoration/x",
               Json{{"xuids", {me}}}.dump(), out) == 200);
    CHECK(out["people"].size() == 1 && out["people"][0]["xuid"] == me);
    CHECK(call(session, L"privacy.xboxlive.com", L"POST", L"/users/xuid(1)/permission/validate",
               R"({"users":[{"xuid":"5"},{"anonymousUser":"crossNetworkUser"}],"permissions":["a","b"]})",
               out) == 200);
    CHECK(out["responses"].size() == 2 && out["responses"][0]["user"]["xuid"] == "5" &&
          out["responses"][1]["permissions"].size() == 2 &&
          out["responses"][1]["permissions"][0]["isAllowed"] == true);
    CHECK(call(session, L"client-strings.xboxlive.com", L"POST", L"/system/strings/validate",
               R"({"stringsToVerify":["a","b"]})", out) == 200);
    CHECK(out["verifyStringResult"].size() == 2);
    CHECK(call(session, L"userpresence.xboxlive.com", L"POST", L"/users/batch", "not json", out) == 200);
    CHECK(out.is_array() && out.empty());
    CHECK(call(session, L"title.playfabapi.com", L"POST", L"/Client/LoginWithXbox?sdk=x",
               R"({"XboxToken":"x"})", out) == 200);
    CHECK(out["code"] == 200 && out["data"]["PlayFabId"].is_string() &&
          out["data"]["EntityToken"]["Entity"]["Id"] == out["data"]["PlayFabId"]);
    CHECK(out["data"]["InfoResultPayload"]["AccountInfo"]["XboxInfo"]["XboxUserId"] == me &&
          out["data"]["InfoResultPayload"]["PlayerProfile"]["LinkedAccounts"].is_array());
    CHECK(call(session, L"title.playfabapi.com", L"POST", L"/Client/ExecuteCloudScript",
               R"({"FunctionName":"transferDeviceAccountToXBLAccount"})", out) == 200);
    CHECK(out["data"]["FunctionResult"]["result"] == 0);
    CHECK(call(session, L"title.playfabapi.com", L"POST", L"/Client/ExecuteCloudScript", "{}", out) == 404);
    CHECK(call(session, L"unknown.xboxlive.com", L"GET", L"/", "", out) == 404);
    CHECK(call(session, L"sessiondirectory.xboxlive.com", L"POST", L"/handles/query?include=relatedInfo",
               "{}", out) == 200);
    CHECK(out["results"].is_array() && out["results"].empty());
    test_activity(session);
    test_title_storage(session);

    // Other hosts keep their address, even on a handle value a local connection had before.
    HINTERNET connection, request = open(session, L"example.invalid", L"GET", L"/", &connection);
    CHECK(request && !live_is_local_request(request));
    WinHttpCloseHandle(request);
    WinHttpCloseHandle(connection);
    WinHttpCloseHandle(session);
    CHECK(live_activity_message("[2,8,1]") == "[2,8,0]" && live_activity_message("{}").empty());
}
