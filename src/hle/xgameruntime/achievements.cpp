#include "hle/xgameruntime/achievements.h"

#include <windows.h>
#include <io.h>
#include <wincrypt.h>
#include <algorithm>
#include <atomic>
#include <ctime>
#include <deque>
#include <mutex>
#include <nlohmann/json.hpp>

#include "hle/xgameruntime/xbl.h"
#include "hle/xgameruntime/user.h"

namespace {
using Json = nlohmann::json;
using List = std::vector<Achievement>;
struct AchievementUpdate {
    std::string id;
    u32 progress;
};

// One local user and one title per process. Only publish progress after replacing the file.
std::mutex lock;
List items;
std::deque<usize> notifications;
std::atomic<bool> pending;
std::atomic<u64> revision;
std::wstring path;
std::string scid;
u32 title;
u64 owner;
const char* catalog_source;

bool load(const std::wstring& file, Json& data) {
    FILE* f = _wfopen(file.c_str(), L"rb");
    if (!f)
        return errno == ENOENT;
    data = Json::parse(f, nullptr, false);
    bool ok = !ferror(f) && data.is_object();
    fclose(f);
    return ok;
}

bool save(const List& list, const std::string& service) {
    Json progress = Json::object();
    for (const auto& a : list)
        if (a.progress)
            progress[a.id] = {{"percent", a.progress}, {"unlocked", a.unlocked}};
    std::string text = Json{{"serviceConfigId", service}, {"progress", progress}}.dump();
    std::wstring tmp = path + L".tmp";
    FILE* f = _wfopen(tmp.c_str(), L"wb");
    if (!f)
        return false;
    bool written = fwrite(text.data(), 1, text.size(), f) == text.size();
    return fclose(f) == 0 && written && MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
}

bool valid_id(const std::string& id) {
    return !id.empty() && id.size() <= 128 && id.find_first_of("\r\n\0", 0, 3) == std::string::npos;
}

Achievement& entry(List& list, const std::string& id) {
    for (auto& a : list)
        if (a.id == id)
            return a;
    return list.emplace_back(Achievement{id, "Achievement #" + id});
}

bool update(const std::vector<AchievementUpdate>& changes, const std::string& service) {
    std::lock_guard guard(lock);
    if (!title || (!scid.empty() && scid != service))
        return false;
    // Most repeated reports (including retries after a completed unlock) need no disk write.
    List next;
    for (const auto& change : changes) {
        if (!change.progress)
            continue;
        if (next.empty()) {
            auto old = std::find_if(items.begin(), items.end(), [&](const Achievement& a) {
                return a.id == change.id;
            });
            if (old != items.end() && change.progress <= old->progress)
                continue;
            next = items;
        }
        Achievement& a = entry(next, change.id);
        if (change.progress <= a.progress)
            continue;
        a.progress = change.progress;
        if (a.progress == 100)
            a.unlocked = (u64)time(nullptr);
    }
    if (next.empty())
        return true;
    if (!save(next, service))
        return false;
    for (usize i = 0; i < next.size(); ++i)
        if (next[i].unlocked && (i >= items.size() || !items[i].unlocked))
            notifications.push_back(i);
    items.swap(next);
    scid = service;
    ++revision;
    pending = !notifications.empty();
    return true;
}

std::string timestamp(u64 seconds) {
    time_t t = (time_t)seconds;
    tm utc = {};
    gmtime_s(&utc, &t);
    char text[32];
    strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

// XSAPI v2 requires the arrays and progression fields even without art or a reward.
Json serialize(const Achievement& a, const std::string& service) {
    Json rewards = Json::array();
    if (a.score)
        rewards.push_back({{"name", "Gamerscore"}, {"description", ""}, {"value", std::to_string(a.score)},
                           {"type", "Gamerscore"}, {"valueType", "Integer"}, {"mediaAsset", nullptr}});
    Json requirement = {{"id", "1"}, {"current", std::to_string(a.progress)}, {"target", "100"}};
    Json result = {{"id", a.id}, {"serviceConfigId", service}, {"name", a.name},
            {"titleAssociations", Json::array({{{"id", title}, {"name", ""}}})},
            {"progressState", a.unlocked ? "Achieved" : a.progress ? "InProgress" : "NotStarted"},
            {"mediaAssets", Json::array()}, {"platforms", Json::array()}, {"isSecret", a.secret},
            {"description", a.description}, {"lockedDescription", a.secret ? "" :
                a.locked_description.empty() ? a.description : a.locked_description},
            {"productId", ""}, {"achievementType", "Persistent"}, {"participationType", "Individual"},
            {"timeWindow", nullptr}, {"rewards", std::move(rewards)}, {"estimatedTime", "00:00:00"},
            {"deeplink", ""}, {"isRevoked", false},
            {"progression", {{"requirements", Json::array({requirement})}, {"timeUnlocked", timestamp(a.unlocked)}}}};
    if (a.rarity_percent >= 0)
        result["rarity"] = {{"currentCategory", a.rare ? "Rare" : "Common"}, {"currentPercentage", a.rarity_percent}};
    return result;
}
} // namespace

static bool init_progress(const wchar_t* dir, u32 title_id, u64 selected, const wchar_t* file) {
    title = 0;
    owner = selected;
    path = std::wstring(dir) + file;
    Json defs = Json::object(), state = Json::object();
    if (!title_id || !load(std::wstring(dir) + L"definitions.json", defs) || !load(path, state))
        return false;
    catalog_source = "manual";
    if (defs.empty() && GetFileAttributesW((std::wstring(dir) + L"definitions.json").c_str()) == INVALID_FILE_ATTRIBUTES) {
        catalog_source = nullptr;
        Json cache = Json::object();
        if (load(std::wstring(dir) + xbl_cache_name, cache) && cache["titleId"] == title_id &&
            cache["serviceConfigId"].is_string() && (!state.contains("serviceConfigId") ||
            cache["serviceConfigId"] == state["serviceConfigId"])) {
            defs = std::move(cache);
            catalog_source = "cache";
        }
    }
    List list;
    std::string service;
    for (Json* doc : {&defs, &state}) {
        if (!doc->contains("serviceConfigId"))
            continue;
        auto& id = (*doc)["serviceConfigId"];
        if (!id.is_string() || (!service.empty() && id != service))
            return false;
        service = id.get<std::string>();
    }
    auto& catalog = defs["achievements"];
    if (!catalog.is_null() && !catalog.is_array())
        return false;
    for (auto& d : catalog) {
        if (!d.is_object() || !d["id"].is_string() || !d["name"].is_string() ||
            (d.contains("description") && !d["description"].is_string()) ||
            (d.contains("lockedDescription") && !d["lockedDescription"].is_string()) ||
            (d.contains("rarityPercent") && (!d["rarityPercent"].is_number() ||
             d["rarityPercent"] < 0 || d["rarityPercent"] > 100)) ||
            (d.contains("score") && (!d["score"].is_number_unsigned() || d["score"] > UINT32_MAX)) ||
            (d.contains("secret") && !d["secret"].is_boolean()) ||
            (d.contains("rare") && !d["rare"].is_boolean()))
            return false;
        auto id = d["id"].get<std::string>();
        if (!valid_id(id) || !valid_id(d["name"].get_ref<const std::string&>()) ||
            std::any_of(list.begin(), list.end(), [&](const Achievement& a) { return a.id == id; }))
            return false;
        list.push_back({id, d["name"].get<std::string>(), d.value("description", ""), d.value("score", 0u),
                        0, d.value("secret", false)});
        Achievement& a = list.back();
        a.rare = d.value("rare", false);
        a.rarity_percent = d.value("rarityPercent", -1.0);
        a.locked_description = d.value("lockedDescription", "");
        if (d.contains("iconUrl") && d["iconUrl"].is_string()) {
            const auto& url = d["iconUrl"].get_ref<const std::string&>();
            if (xbl_icon_url(url))
                a.icon_path = xbl_icon_path(dir, url);
        }
        if (!d.contains("tier")) {
            a.medal = a.score >= 100 ? Medal::Platinum : a.score >= 50 ? Medal::Gold :
                      a.score >= 20 ? Medal::Silver : a.score ? Medal::Bronze : Medal::Unranked;
        } else if (d["tier"] == "bronze") {
            a.medal = Medal::Bronze;
        } else if (d["tier"] == "silver") {
            a.medal = Medal::Silver;
        } else if (d["tier"] == "gold") {
            a.medal = Medal::Gold;
        } else if (d["tier"] == "platinum") {
            a.medal = Medal::Platinum;
        } else {
            return false;
        }
    }
    auto& progress = state["progress"];
    if (!progress.is_null() && !progress.is_object())
        return false;
    for (auto& [id, p] : progress.items()) {
        // The Windows CRT UTC conversion used by the service ends at 3000-12-31.
        if (!valid_id(id) || !p.is_object() || !p["percent"].is_number_unsigned() || p["percent"] > 100 ||
            !p["unlocked"].is_number_unsigned() || p["unlocked"] > 32535215999ull)
            return false;
        auto& a = entry(list, id);
        a.progress = p["percent"].get<u32>();
        a.unlocked = p["unlocked"].get<u64>();
        if ((a.progress == 100) != (a.unlocked != 0))
            return false;
    }
    items.swap(list);
    scid = service;
    title = title_id;
    notifications.clear();
    pending = false;
    ++revision;
    return true;
}

bool achievements_init(const wchar_t* dir, u32 title_id, u64 selected_xuid) {
    u64 selected = selected_xuid ? selected_xuid : g_account.native_session() ? g_account.native.xuid : g_account.local_xuid;
    wchar_t file[96] = L"progress.json"; // existing progress belongs to the legacy offline player only
    if (g_account.kind == AccountKind::Microsoft && !selected) {
        swprintf_s(file, L"progress.%s.json", g_account.microsoft_folder);
    } else if (selected && selected != LOCAL_USER_XUID) {
        swprintf_s(file, L"progress.%016llX.json", selected);
    }
    return init_progress(dir, title_id, selected, file);
}

bool valid_achievement_owner(std::string_view folder) {
    auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'); };
    if (folder.size() == 16)
        return folder != "0000000000000000" && std::all_of(folder.begin(), folder.end(), hex);
    return folder.size() == 68 && folder.starts_with("MSA-") &&
           std::all_of(folder.begin() + 4, folder.end(), hex);
}

bool achievements_init_for_owner(const wchar_t* dir, u32 title_id, std::string_view folder) {
    if (!valid_achievement_owner(folder))
        return false;
    u64 selected = 0;
    if (folder.size() == 16) {
        for (char c : folder)
            selected = (selected << 4) | (c <= '9' ? c - '0' : c - 'A' + 10);
        if (selected == LOCAL_USER_XUID)
            return init_progress(dir, title_id, selected, L"progress.json");
    }
    wchar_t file[96]{};
    std::wstring stem(folder.begin(), folder.end());
    swprintf_s(file, L"progress.%s.json", stem.c_str());
    return init_progress(dir, title_id, selected, file);
}

u32 achievements_title_id() { return title; }

static std::string launcher_icon(const std::wstring& file, usize& remaining) {
    FILE* f = _wfopen(file.c_str(), L"rb");
    if (!f)
        return {};
    auto size = _filelengthi64(_fileno(f));
    if (size < 8 || (usize)size > xbl_icon_limit || (usize)size > remaining) {
        fclose(f);
        return {};
    }
    std::string bytes((usize)size, '\0');
    bool ok = fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
    fclose(f);
    if (!ok)
        return {};
    std::string result;
    if (bytes.starts_with("\xff\xd8\xff"))
        result = "data:image/jpeg;base64,";
    else if (bytes.starts_with("\x89PNG\r\n\x1a\n"))
        result = "data:image/png;base64,";
    else
        return {};
    usize prefix = result.size();
    DWORD length = (DWORD)((size + 2) / 3 * 4 + 1);
    result.resize(prefix + length);
    if (!CryptBinaryToStringA((const BYTE*)bytes.data(), (DWORD)size, CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                              result.data() + prefix, &length))
        return {};
    result.resize(prefix + length);
    remaining -= bytes.size();
    return result;
}

std::string achievements_launcher_json(bool lookup_requested, bool identity_protocol) {
    constexpr const char* medals[] = {"Unranked", "Bronze", "Silver", "Gold", "Platinum"};
    Json rows = Json::array();
    usize remaining = MiB(8); // Bound the launcher's base64 IPC payload for large catalogs.
    for (const auto& a : items) {
        bool hidden = a.secret && !a.unlocked;
        const char* description = hidden ? "Hidden until unlocked" :
            !a.unlocked && !a.locked_description.empty() ? a.locked_description.c_str() : a.description.c_str();
        rows.push_back({{"id", a.id}, {"name", hidden ? "Secret achievement" : a.name.c_str()},
                        {"description", description}, {"score", a.score}, {"progress", a.progress},
                        {"unlocked", a.unlocked}, {"rare", a.rare}, {"rarity", a.rarity_percent},
                        {"medal", medals[(int)a.medal]}});
        if (!hidden && !a.icon_path.empty() && remaining) {
            auto icon = launcher_icon(a.icon_path, remaining);
            if (!icon.empty())
                rows.back()["icon"] = std::move(icon);
        }
    }
    const char* source = catalog_source ? catalog_source : lookup_requested ? "failed" : "offline";
    Json view{{"source", source}, {"items", std::move(rows)}};
    if (identity_protocol)
        view["identityProtocol"] = 1;
    return view.dump();
}

void achievements_snapshot(std::vector<Achievement>& out, u64& version) {
    if (version == revision)
        return;
    std::lock_guard guard(lock);
    out = items;
    version = revision;
}

bool achievements_pending() { return pending; }

bool achievements_take_toast(Achievement& out) {
    if (!pending)
        return false;
    std::lock_guard guard(lock);
    out = items[notifications.front()];
    notifications.pop_front();
    pending = !notifications.empty();
    return true;
}

u32 achievement_request(const char* method, const char* url, const u8* body, usize size, std::string& response) {
    response = "{}";
    const std::string user = std::to_string(g_account.local_xuid);
    const std::string base = "https://achievements.xboxlive.com/users/xuid(" + user + ")/achievements";
    std::string_view route(url);
    if (!title || owner != g_account.local_xuid || g_account.state || !g_account.local_live() ||
        !route.starts_with(base))
        return 404;
    route.remove_prefix(base.size());
    if (!strcmp(method, "POST")) {
        if (!body || !size || size > 1024 * 1024 || memchr(body, 0, size))
            return 400;
        Json j = Json::parse(body, body + size, nullptr, false);
        if (!j.is_object() || j["action"] != "progressUpdate" || !j["titleId"].is_number_unsigned() ||
            j["titleId"] != title || j["userId"] != user || !j["serviceConfigId"].is_string() ||
            !j["achievements"].is_array() || j["achievements"].empty())
            return 400;
        auto service = j["serviceConfigId"].get<std::string>();
        if (!valid_id(service) || route != "/" + service + "/update")
            return 400;
        std::vector<AchievementUpdate> changes;
        for (auto& a : j["achievements"]) {
            if (!a.is_object() || !a["id"].is_string() || !a["percentComplete"].is_number_unsigned() ||
                a["percentComplete"] > 100)
                return 400;
            auto id = a["id"].get<std::string>();
            if (!valid_id(id))
                return 400;
            changes.push_back({id, a["percentComplete"].get<u32>()});
        }
        return update(changes, service) ? 200 : 500;
    }
    if (strcmp(method, "GET"))
        return 405;
    std::lock_guard guard(lock);
    bool single = route.starts_with('/');
    bool unlocked = false;
    if (!single) {
        auto query = "?titleId=" + std::to_string(title);
        if (route != query && !route.starts_with(query + "&"))
            return 404;
        unlocked = route.find("&unlockedOnly=true") != route.npos;
    }
    Json result = Json::array();
    for (const auto& a : items) {
        if (single && route != "/" + scid + "/" + a.id)
            continue;
        if (!unlocked || a.unlocked)
            result.push_back(serialize(a, scid));
    }
    if (single && result.empty())
        return 404;
    response = Json{{"achievements", std::move(result)}}.dump();
    return 200;
}
