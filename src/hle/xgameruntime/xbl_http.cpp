#include "hle/xgameruntime/xbl.h"

#include <windows.h>
#include <winhttp.h>
#include <memory>
#include <atomic>
#include <unordered_set>
#include <nlohmann/json.hpp>

#include "common/log.h"

namespace {
using Json = nlohmann::json;
using Handle = std::unique_ptr<void, decltype(&WinHttpCloseHandle)>;

// Only the continuation token is provider controlled. Encode even URL delimiters.
std::wstring encode(const std::string& token) {
    constexpr wchar_t hex[] = L"0123456789ABCDEF";
    std::wstring result;
    for (unsigned char c : token) {
        result += L'%';
        result += hex[c >> 4];
        result += hex[c & 15];
    }
    return result;
}

bool get(HINTERNET connection, const wchar_t* header, const wchar_t* route, ULONGLONG deadline,
         usize& remaining, std::string& body) {
    Handle req(WinHttpOpenRequest(connection, L"GET", route, nullptr, nullptr, nullptr,
                                  WINHTTP_FLAG_SECURE | WINHTTP_FLAG_ESCAPE_DISABLE), WinHttpCloseHandle);
    DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    if (!req || !WinHttpSetOption(req.get(), WINHTTP_OPTION_REDIRECT_POLICY, &redirects, sizeof(redirects)) ||
        !WinHttpSendRequest(req.get(), header, header ? (DWORD)-1 : 0, nullptr, 0, 0, 0) ||
        !WinHttpReceiveResponse(req.get(), nullptr)) {
        if (header)
            LOG_W("xgr", "Xbox Live connection failed (WinHTTP %lu)", GetLastError());
        return false;
    }
    DWORD status = 0, size = sizeof(status);
    if (!WinHttpQueryHeaders(req.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             nullptr, &status, &size, nullptr) || status != 200) {
        if (header)
            LOG_W("xgr", "Xbox Live achievement lookup: HTTP %lu", status);
        return false;
    }
    body.clear();
    for (;;) {
        char chunk[16384];
        DWORD bytes;
        if (GetTickCount64() >= deadline || !WinHttpReadData(req.get(), chunk, sizeof(chunk), &bytes) || bytes > remaining)
            return false;
        if (!bytes)
            return true;
        remaining -= bytes;
        body.append(chunk, bytes);
    }
}

bool fetch(HINTERNET connection, const wchar_t* header, const std::wstring& route, ULONGLONG deadline, Json& rows) {
    std::wstring url = route;
    std::string body;
    usize remaining = MiB(8);
    for (int page = 0; page < 32 && GetTickCount64() < deadline; ++page) {
        if (!get(connection, header, url.c_str(), deadline, remaining, body))
            return false;
        Json data = Json::parse(body, nullptr, false);
        std::string token;
        if (!xbl_page(data, rows, token))
            return false;
        if (token.empty())
            return true;
        auto next = route + L"&continuationToken=" + encode(token);
        if (next == url)
            return false;
        url = std::move(next);
    }
    return false;
}

Handle open_session() {
    Handle session(WinHttpOpen(L"sludgemu", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, nullptr, nullptr, 0), WinHttpCloseHandle);
    if (!session || !WinHttpSetTimeouts(session.get(), 3000, 3000, 3000, 5000))
        return Handle(nullptr, WinHttpCloseHandle);
    // WinHTTP defaults can omit TLS 1.3 even when Schannel supports it.
    DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    if (!WinHttpSetOption(session.get(), WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)))
        session.reset();
    return session;
}

bool download(u32 title_id, const wchar_t* header, const wchar_t* xuid, Json& catalog, ULONGLONG deadline) {
    auto session = open_session();
    if (!session)
        return false;
    Handle connection(WinHttpConnect(session.get(), L"achievements.xboxlive.com", INTERNET_DEFAULT_HTTPS_PORT, 0),
                      WinHttpCloseHandle);
    if (!connection)
        return false;
    // Contract 4 returns the full localized definitions with rarity, even for titles never played.
    Json rows = Json::array();
    return fetch(connection.get(), header, std::wstring(L"/users/xuid(") + xuid + L")/achievements?titleId=" +
                 std::to_wstring(title_id) + L"&maxItems=1000", deadline, rows) &&
           xbl_catalog(title_id, rows, catalog);
}

bool cache_file(const std::wstring& file, const std::string& data) {
    auto temp = file + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    FILE* f = _wfopen(temp.c_str(), L"wb");
    if (!f)
        return false;
    bool written = fwrite(data.data(), 1, data.size(), f) == data.size();
    if (!fclose(f) && written && MoveFileExW(temp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING))
        return true;
    DeleteFileW(temp.c_str());
    return false;
}

struct Icons {
    HINTERNET connection;
    ULONGLONG deadline;
    std::vector<std::pair<std::wstring, std::wstring>> pending;
    std::atomic<usize> next{0}, saved{0};
};

DWORD WINAPI fetch_icons(void* context) {
    auto& batch = *static_cast<Icons*>(context);
    std::string bytes;
    while (GetTickCount64() < batch.deadline) {
        usize index = batch.next++;
        if (index >= batch.pending.size())
            break;
        const auto& [route, path] = batch.pending[index];
        usize limit = xbl_icon_limit;
        // CDN requests never carry the Xbox Live authorization or follow redirects.
        if (get(batch.connection, nullptr, route.c_str(), batch.deadline, limit, bytes) &&
            (bytes.starts_with("\xff\xd8\xff") || bytes.starts_with("\x89PNG\r\n\x1a\n")) &&
            cache_file(path, bytes))
            ++batch.saved;
    }
    return 0;
}

void sync_icons(const wchar_t* dir, const Json& catalog, ULONGLONG deadline) {
    Icons batch{};
    batch.deadline = deadline;
    std::unordered_set<std::wstring> seen;
    for (const auto& entry : catalog["achievements"]) {
        if (!entry.contains("iconUrl") || !entry["iconUrl"].is_string())
            continue;
        const auto& url = entry["iconUrl"].get_ref<const std::string&>();
        if (!xbl_icon_url(url))
            continue;
        auto file = xbl_icon_path(dir, url);
        if (GetFileAttributesW(file.c_str()) != INVALID_FILE_ATTRIBUTES || !seen.insert(file).second)
            continue;
        std::wstring route(url.begin() + sizeof(xbl_icon_origin) - 2, url.end());
        // Xbox EDS only accepts preset sizes; 480x270 is its landscape thumbnail.
        route += route.find(L'?') == std::wstring::npos ? L'?' : L'&';
        route += L"w=480&h=270&format=jpg";
        batch.pending.emplace_back(std::move(route), std::move(file));
        if (batch.pending.size() == 256)
            break;
    }
    if (batch.pending.empty() || GetTickCount64() >= deadline)
        return;
    auto session = open_session();
    if (!session)
        return;
    Handle cdn(WinHttpConnect(session.get(), L"images-eds-ssl.xboxlive.com", INTERNET_DEFAULT_HTTPS_PORT, 0),
               WinHttpCloseHandle);
    if (!cdn)
        return;
    batch.connection = cdn.get();
    HANDLE workers[3]{};
    for (usize i = 0; i < ARRAY_COUNT(workers) && i + 1 < batch.pending.size(); ++i)
        workers[i] = CreateThread(nullptr, 0, fetch_icons, &batch, 0, nullptr);
    fetch_icons(&batch);
    for (auto worker : workers) {
        if (worker) {
            WaitForSingleObject(worker, INFINITE);
            CloseHandle(worker);
        }
    }
    LOG_I("xgr", "cached %zu/%zu missing Xbox achievement images", batch.saved.load(), batch.pending.size());
}
} // namespace

void xbl_sync(const wchar_t* dir, u32 title_id) {
    wchar_t header[8192] = L"Accept-Language: en-US\r\nx-xbl-contract-version: 4\r\nAuthorization: ";
    wchar_t* key = header + wcslen(header);
    DWORD capacity = (DWORD)(ARRAY_COUNT(header) - (key - header));
    DWORD n = GetEnvironmentVariableW(L"SLUDGE_XBL_AUTHORIZATION", key, capacity);
    wchar_t xuid[21];
    DWORD xuid_size = GetEnvironmentVariableW(L"SLUDGE_XBL_XUID", xuid, ARRAY_COUNT(xuid));
    SetEnvironmentVariableW(L"SLUDGE_XBL_AUTHORIZATION", nullptr);
    SetEnvironmentVariableW(L"SLUDGE_XBL_XUID", nullptr);
    if (!n)
        return;
    std::wstring cache = std::wstring(dir) + xbl_cache_name;
    if (GetFileAttributesW((std::wstring(dir) + L"definitions.json").c_str()) == INVALID_FILE_ATTRIBUTES) {
        // Upgrade text-only caches once. A failed refresh must not discard offline metadata.
        auto deadline = GetTickCount64() + 15000;
        Json catalog;
        if (FILE* f = _wfopen(cache.c_str(), L"rb")) {
            catalog = Json::parse(f, nullptr, false);
            fclose(f);
        }
        if (!catalog.is_object() || catalog["titleId"] != title_id || catalog["mediaAssetsImported"] != true ||
            !catalog["achievements"].is_array() || catalog["achievements"].empty()) { // It may have some by now.
            if (n >= capacity || wcspbrk(key, L"\r\n") || !xuid_size || xuid_size >= ARRAY_COUNT(xuid) ||
                wcsspn(xuid, L"0123456789") != xuid_size || !download(title_id, header, xuid, catalog, deadline)) {
                LOG_W("xgr", "Xbox Live catalog unavailable or incomplete, continuing with local progress");
                catalog = nullptr;
            } else if (!cache_file(cache, catalog.dump())) {
                LOG_W("xgr", "could not cache Xbox Live achievements");
                catalog = nullptr;
            }
        }
        SecureZeroMemory(header, sizeof(header));
        if (catalog.is_object())
            sync_icons(dir, catalog, deadline);
        return;
    }
    SecureZeroMemory(header, sizeof(header));
}
