// Xbox Live title storage for the local profile: named blobs a title keeps for its player. Each is one file
// under the title's data folder ("title_storage\<scope>\<blob>"): a line of JSON with what listings say about
// it, then its bytes. Folder and file names are hashes, so nothing in a URL ever becomes a path.
#include "hle/xgameruntime/live.h"

#include <windows.h>
#include <bcrypt.h>
#include <stdio.h>
#include <winhttp.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>

#include "core/title.h"
#include "hle/xgameruntime/user.h"

namespace {
using Json = nlohmann::json;

constexpr u64 k_quota = 256ull << 20; // per user and service configuration

std::mutex g_lock;
// Uploads whose last block is still to come, by file. A new upload of a blob replaces its unfinished one.
struct PendingUpload {
    std::string data;
    u64 touched;
};
std::map<std::wstring, PendingUpload> g_uploads;
constexpr u64 k_upload_idle_ms = 15ull * 60 * 1000;

std::string sha256(const std::string& data) {
    u8 digest[32];
    BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, (PUCHAR)data.data(), (ULONG)data.size(), digest,
               sizeof(digest));
    char text[65];
    for (u32 i = 0; i < 32; i++)
        snprintf(text + i * 2, 3, "%02x", digest[i]);
    return text;
}

std::wstring file_name(const std::string& key) {
    std::string hash = sha256(key);
    return {hash.begin(), hash.end()};
}

std::string decode(std::string_view text) {
    std::string out;
    for (usize i = 0; i < text.size(); i++) {
        u32 byte;
        if (text[i] == '%' && i + 2 < text.size() && isxdigit((u8)text[i + 1]) && isxdigit((u8)text[i + 2]) &&
            sscanf_s(std::string(text.substr(i + 1, 2)).c_str(), "%x", &byte) == 1) {
            out += (char)byte;
            i += 2;
        } else {
            out += text[i];
        }
    }
    return out;
}

std::string parameter(std::string_view query, std::string_view name) {
    while (!query.empty()) {
        std::string_view field = query.substr(0, query.find('&'));
        query.remove_prefix(std::min(field.size() + 1, query.size()));
        if (field.size() > name.size() && field.starts_with(name) && field[name.size()] == '=')
            return decode(field.substr(name.size() + 1));
    }
    return {};
}

// The upload's "Tue, 13 Aug 2019 09:01:23 GMT", or now, as listings give it.
std::string file_time(const std::string& text) {
    SYSTEMTIME t;
    std::wstring wide(text.begin(), text.end());
    if (text.empty() || !WinHttpTimeToSystemTime(wide.c_str(), &t))
        GetSystemTime(&t);
    char out[32];
    snprintf(out, sizeof(out), "%04u-%02u-%02uT%02u:%02u:%02uZ", t.wYear, t.wMonth, t.wDay, t.wHour,
             t.wMinute, t.wSecond);
    return out;
}

// The file's first line; null if there is no such blob. `data`: also its bytes.
Json read(const std::wstring& path, std::string* data = nullptr) {
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f)
        return nullptr;
    std::string bytes;
    char chunk[4096];
    while (usize n = fread(chunk, 1, sizeof(chunk), f)) {
        bytes.append(chunk, n);
        if (!data && bytes.find('\n') != bytes.npos)
            break;
    }
    fclose(f);
    usize line = bytes.find('\n');
    Json info = Json::parse(bytes.substr(0, line), nullptr, false);
    if (line == bytes.npos || !info.is_object() || !info.contains("size") || !info.contains("fileName") ||
        !info.contains("etag"))
        return nullptr;
    if (data)
        *data = bytes.substr(line + 1);
    return info;
}

// The old file or the new one is there at any time, never a mix.
bool write(const std::wstring& path, const Json& info, const std::string& data) {
    std::string bytes = info.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n" + data;
    std::wstring staged = path + L".new";
    HANDLE f = CreateFileW(staged.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    DWORD written = 0;
    bool ok = WriteFile(f, bytes.data(), (DWORD)bytes.size(), &written, nullptr) && written == bytes.size() &&
              FlushFileBuffers(f);
    CloseHandle(f);
    return ok && MoveFileExW(staged.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
}

std::vector<Json> blobs_in(const std::wstring& folder) {
    std::vector<Json> out;
    WIN32_FIND_DATAW found;
    HANDLE search = FindFirstFileW((folder + L"\\*").c_str(), &found);
    if (search == INVALID_HANDLE_VALUE)
        return out;
    do {
        if (wcschr(found.cFileName, L'.'))
            continue; // "." and "..", and what a crash left of a write
        if (Json info = read(folder + L"\\" + found.cFileName); !info.is_null())
            out.push_back(std::move(info));
    } while (FindNextFileW(search, &found));
    FindClose(search);
    std::sort(out.begin(), out.end(),
              [](const Json& a, const Json& b) { return a["fileName"] < b["fileName"]; });
    return out;
}

u64 used_bytes(const std::vector<Json>& blobs) {
    u64 used = 0;
    for (const Json& blob : blobs)
        used += blob["size"].get<u64>();
    return used;
}

// "bytes=<first>-<last>"; without one, all of the blob.
u32 slice(const std::string& range, std::string& data, LiveResponse& response) {
    u64 first, last;
    if (sscanf_s(range.c_str(), "bytes=%llu-%llu", &first, &last) != 2 || last < first)
        return 200;
    if (first >= data.size())
        return 416;
    last = std::min<u64>(last, data.size() - 1);
    response.headers += "Content-Range: bytes " + std::to_string(first) + "-" + std::to_string(last) + "/" +
                        std::to_string(data.size()) + "\r\n";
    data = data.substr((usize)first, (usize)(last - first + 1));
    return 206;
}

u32 upload(const LiveRequest& request, std::string_view query, const std::string& blob,
           const std::wstring& folder, const std::wstring& path, const Json& current,
           LiveResponse& response) {
    // Blocks come in order; the token each answer gives for the next one is how far the upload is.
    std::string token = parameter(query, "continuationToken");
    const u64 now = GetTickCount64();
    std::erase_if(g_uploads, [&](const auto& entry) { return now - entry.second.touched > k_upload_idle_ms; });
    auto pending = g_uploads.find(path);
    if (!token.empty() && (pending == g_uploads.end() || token != std::to_string(pending->second.data.size())))
        return 400;
    const usize prefix = token.empty() ? 0 : pending->second.data.size();
    u64 used = used_bytes(blobs_in(folder)) - (current.is_null() ? 0 : current["size"].get<u64>());
    u64 in_flight = 0;
    for (const auto& [key, upload] : g_uploads)
        if (key != path)
            in_flight += upload.data.size();
    // Do not discard a valid prefix on a stale token or quota failure, and bound abandoned blocks
    // across scopes as well as within a single blob.
    if (used + prefix + request.body.size() > k_quota || in_flight + prefix + request.body.size() > k_quota)
        return 413;
    std::string data = token.empty() ? std::string() : pending->second.data;
    data += request.body;
    if (parameter(query, "finalBlock") == "false") {
        response.body = Json{{"continuationToken", std::to_string(data.size())}}.dump();
        g_uploads[path] = {std::move(data), now};
        return 200;
    }
    std::string time = file_time(parameter(query, "clientFileTime"));
    // No two versions of a blob share a tag unless they are the same.
    std::string tag = "\"" + sha256(time + data).substr(0, 32) + "\"";
    Json info = {{"fileName", blob},
                 {"displayName", parameter(query, "displayName")},
                 {"clientFileTime", time},
                 {"size", data.size()},
                 {"etag", tag}};
    CreateDirectoryW(folder.c_str(), nullptr);
    if (!write(path, info, data))
        return 500;
    g_uploads.erase(path);
    response.headers = "ETag: " + tag + "\r\n";
    return 200;
}
} // namespace

// <scope>                 quota
// <scope>/data[/<path>]   the blobs under a path
// <scope>/data/<path>,<type>
// where <scope> is /<kind>/users/xuid(<n>)/scids/<id> or, the same for everybody, /global/scids/<id>.
u32 title_storage_request(const LiveRequest& request, std::string_view target, LiveResponse& response) {
    std::string_view path = target.substr(0, target.find('?'));
    std::string_view query =
        path.size() < target.size() ? target.substr(path.size() + 1) : std::string_view();
    usize scid = path.find("/scids/");
    if (scid == path.npos)
        return 404;
    usize end = path.find('/', scid + 7);
    std::string scope(path.substr(0, end));
    std::string_view rest = end == path.npos ? std::string_view() : path.substr(end);
    bool get = request.method == "GET";
    std::string user = "/users/xuid(" + std::to_string(g_account.local_xuid) + ")/scids/";
    bool own = scope.starts_with("/trustedplatform" + user) || scope.starts_with("/universalplatform" + user);
    bool global = scope.starts_with("/global/scids/");
    // Previous Xbox profiles' files remain in this title directory. Enforce ownership before
    // any filesystem lookup (including quota/list/read). Publisher data is always read-only.
    if (g_account.state || (!own && !(get && global)))
        return 403;

    wchar_t root[MAX_PATH];
    if (!title_data_dir(L"title_storage", root, MAX_PATH))
        return 500;
    std::wstring folder = std::wstring(root) + L"\\" + file_name(scope);
    std::lock_guard guard(g_lock);
    if (get && rest.empty()) {
        response.body =
            Json{{"quotaInfo", {{"usedBytes", used_bytes(blobs_in(folder))}, {"quotaBytes", k_quota}}}}
                .dump();
        return 200;
    }
    if (rest != "/data" && !rest.starts_with("/data/"))
        return 404;
    std::string blob = decode(rest.substr(std::min<usize>(rest.size(), 6)));
    if (blob.find(',') == blob.npos) {
        if (!get)
            return 405;
        std::vector<Json> all = blobs_in(folder);
        std::erase_if(all, [&](const Json& b) {
            return !blob.empty() && !b["fileName"].get_ref<const std::string&>().starts_with(blob + "/");
        });
        std::string from = parameter(query, "continuationToken");
        usize first = strtoul((from.empty() ? parameter(query, "skipItems") : from).c_str(), nullptr, 10);
        usize most = strtoul(parameter(query, "maxItems").c_str(), nullptr, 10);
        first = std::min(first, all.size());
        usize last = most ? std::min(first + most, all.size()) : all.size();
        Json next = last < all.size() ? Json(std::to_string(last)) : Json();
        response.body = Json{{"blobs", std::vector<Json>(all.begin() + first, all.begin() + last)},
                             {"pagingInfo", {{"continuationToken", next}, {"totalItems", all.size()}}}}
                            .dump();
        return 200;
    }

    std::wstring file = folder + L"\\" + file_name(blob);
    std::string data;
    Json current = read(file, get ? &data : nullptr);
    std::string tag = current.is_null() ? "" : current["etag"].get<std::string>();
    if (!tag.empty())
        response.headers = "ETag: " + tag + "\r\n";
    auto matches = [&](const std::string& wanted) {
        return !tag.empty() && (wanted == tag || wanted == "*");
    };
    if (!request.if_match.empty() && !matches(request.if_match))
        return 412;
    if (matches(request.if_none_match))
        return get ? 304 : 412;
    if (request.method == "PUT")
        return upload(request, query, blob, folder, file, current, response);
    if (current.is_null())
        return 404;
    if (request.method == "DELETE")
        return DeleteFileW(file.c_str()) ? 200 : 500;
    if (!get)
        return 405;
    if (!parameter(query, "select").empty() || !parameter(query, "customSelector").empty())
        return 501; // a part of a JSON or config blob: an error rather than an answer with too much in it
    response.type = "application/octet-stream";
    u32 status = slice(request.range, data, response);
    response.body = status == 416 ? "" : std::move(data);
    return status;
}
