// The Xbox Live services as the offline profile sees them: a player without friends, sessions or
// restrictions. The formats are the ones XSAPI's parsers require. A service that isn't here answers
// 404, so titles take their error path rather than trust a made-up success.
#include "hle/xgameruntime/live.h"

#include <windows.h>
#include <stdio.h>
#include <atomic>
#include <string_view>
#include <nlohmann/json.hpp>

#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/user.h"

namespace {
using Json = nlohmann::json;

std::string local_xuid() {
    return std::to_string(g_account.local_xuid);
}

// Lists of users come as strings or, in some services, as {"xuid": "..."}.
bool names_local_user(const Json& list) {
    if (!list.is_array())
        return false;
    for (const auto& user : list)
        if (user == local_xuid() ||
            (user.is_object() && user.contains("xuid") && user["xuid"] == local_xuid()))
            return true;
    return false;
}

Json profile() {
    const auto& tags = g_account.tags;
    const std::pair<const char*, const char*> values[] = {
        {"AppDisplayName", tags[0]}, {"GameDisplayName", tags[0]},      {"Gamertag", tags[0]},
        {"ModernGamertag", tags[1]}, {"ModernGamertagSuffix", tags[2]}, {"UniqueModernGamertag", tags[3]},
        {"AppDisplayPicRaw", ""},    {"GameDisplayPicRaw", ""},         {"Gamerscore", "0"}};
    Json settings = Json::array();
    for (auto [id, value] : values)
        settings.push_back({{"id", id}, {"value", value}});
    return {
        {"id", local_xuid()}, {"hostId", local_xuid()}, {"settings", settings}, {"isSponsoredUser", false}};
}

Json person() {
    const auto& tags = g_account.tags;
    return {{"xuid", local_xuid()},
            {"isFavorite", false},
            {"isFriend", false},
            {"displayName", tags[0]},
            {"realName", ""},
            {"displayPicRaw", ""},
            {"useAvatar", false},
            {"gamertag", tags[0]},
            {"modernGamertag", tags[1]},
            {"modernGamertagSuffix", tags[2]},
            {"uniqueModernGamertag", tags[3]},
            {"gamerScore", "0"},
            {"presenceState", "Online"},
            {"presenceDetails", Json::array()}};
}

Json presence() {
    return {{"xuid", local_xuid()}, {"state", "Online"}, {"devices", Json::array()}};
}

Json permission() {
    return {{"isAllowed", true}, {"reasons", Json::array()}};
}

// One answer per user and permission asked for, in the order of the request.
bool permissions(const Json& request, Json& out) {
    if (!request.is_object() || !request.contains("users") || !request["users"].is_array() ||
        !request.contains("permissions") || !request["permissions"].is_array())
        return false;
    Json answers = Json::array();
    for (usize i = 0; i < request["permissions"].size(); ++i)
        answers.push_back(permission());
    Json responses = Json::array();
    for (const auto& user : request["users"])
        responses.push_back({{"user", user}, {"permissions", answers}});
    out = {{"responses", responses}};
    return true;
}

// PlayFab, where titles exchange the Xbox token for an identity of their own before they use anything
// else. The account is linked to the Xbox profile and owns nothing. What a title runs there itself,
// such as its cloud scripts, is unknown here.
Json playfab(std::string_view path, const Json& request) {
    char id[17];
    snprintf(id, sizeof(id), "%016llX", g_account.local_xuid);
    Json entity = {{"Id", id}, {"Type", "title_player_account"}, {"TypeString", "title_player_account"}};
    if (path == "/Authentication/GetEntityToken" && request.is_object() && request.contains("Entity") &&
        request["Entity"].is_object())
        entity = request["Entity"];
    const char* created = "2020-01-01T00:00:00Z";
    Json token = {{"EntityToken", "local"}, {"TokenExpiration", "2999-12-31T00:00:00Z"}, {"Entity", entity}};
    Json data;
    if (path == "/Authentication/GetEntityToken")
        data = token;
    else if (path == "/Client/LoginWithXbox")
        data = {
            {"PlayFabId", id},
            {"SessionTicket", std::string(id) + "-local"},
            {"NewlyCreated", false},
            {"EntityToken", token},
            {"InfoResultPayload",
             {{"AccountInfo",
               {{"PlayFabId", id},
                {"Created", created},
                {"TitleInfo", {{"Created", created}, {"isBanned", false}, {"TitlePlayerAccount", entity}}},
                {"XboxInfo", {{"XboxUserId", local_xuid()}, {"XboxUserSandbox", "RETAIL"}}}}},
              {"PlayerProfile",
               {{"PlayerId", id},
                {"LinkedAccounts",
                 Json::array({{{"Platform", "XBoxLive"}, {"PlatformUserId", local_xuid()}}})}}},
              {"UserInventory", Json::array()}}},
            {"SettingsForUser",
             {{"NeedsAttribution", false}, {"GatherDeviceInfo", false}, {"GatherFocusInfo", false}}}};
    else if (path == "/Object/GetObjects" && request.is_object() && request.contains("Entity"))
        data = {{"Entity", request["Entity"]}, {"Objects", Json::object()}, {"ProfileVersion", 0}};
    else if (path == "/Client/WritePlayerEvent")
        data = {{"EventId", "00000000000040008000000000000000"}};
    else if (path == "/Client/GetUserPublisherData")
        data = {{"Data", Json::object()}, {"DataVersion", 0}};
    else if (path == "/Catalog/Search")
        data = {{"Count", 0}, {"Items", Json::array()}};
    else if (path == "/Client/ExecuteCloudScript" && request.is_object() &&
             request.value("FunctionName", Json()) == "transferDeviceAccountToXBLAccount")
        // The device and the Xbox account are one account here, so there is nothing to move: 0 is success.
        data = {
            {"FunctionName", request["FunctionName"]}, {"Revision", 1}, {"FunctionResult", {{"result", 0}}}};
    return data.is_null() ? data : Json{{"code", 200}, {"status", "OK"}, {"data", data}};
}

// Null: no such service or path.
Json answer(const std::string& method, std::string_view service, std::string_view path, const Json& request) {
    bool get = method == "GET", post = method == "POST";
    auto list = [&](const char* key) {
        return request.is_object() && request.contains(key) ? request[key] : Json();
    };
    if (service == "profile") {
        bool batch = post && path == "/users/batch/profile/settings";
        bool own = get && (path == "/users/me/profile/settings" ||
                           path == "/users/xuid(" + local_xuid() + ")/profile/settings");
        if (batch || own)
            return {{"profileUsers",
                     own || names_local_user(list("userIds")) ? Json::array({profile()}) : Json::array()}};
        if (get && path.starts_with("/users/me/profile/settings/people/"))
            return {{"profileUsers", Json::array()}};
    } else if (service == "social") {
        if (get && path.ends_with("/people"))
            return {{"totalCount", 0}, {"people", Json::array()}};
    } else if (service == "peoplehub") {
        bool batch = post && path.find("/people/batch") != path.npos;
        if (batch || (get && path.find("/people/") != path.npos))
            return {{"people",
                     batch && names_local_user(list("xuids")) ? Json::array({person()}) : Json::array()}};
    } else if (service == "userpresence") {
        if (post && path.ends_with("/titles/current"))
            return Json::object();
        if (post && path == "/users/batch")
            return names_local_user(list("users")) ? Json::array({presence()}) : Json::array();
        if (get && (path == "/users/me" || path == "/users/xuid(" + local_xuid() + ")"))
            return presence();
    } else if (service == "privacy") {
        if (get && (path.ends_with("/people/mute") || path.ends_with("/people/avoid")))
            return {{"users", Json::array()}};
        if (get && path.ends_with("/permission/validate"))
            return permission();
        Json out;
        if (post && path.ends_with("/permission/validate") && permissions(request, out))
            return out;
    } else if (service == "userstats") {
        if (get || (post && path == "/batch"))
            return {{"xuid", local_xuid()}, {"scids", Json::array()}, {"users", Json::array()}};
    } else if (service == "multiplayeractivity") {
        if (post && path.ends_with("/activities/query"))
            return {{"userActivities", Json::array()}};
        // Nobody else can see this player's activity or be told who they met.
        if ((path.ends_with("/activities") && (method == "PUT" || method == "DELETE")) ||
            (post && path.ends_with("/recentplayers")))
            return Json::object();
    } else if (service == "sessiondirectory") {
        // Searches for sessions and for friends' activities: there is nobody to play with.
        if ((post && (path == "/handles/query" || path.ends_with("/batch"))) ||
            (get && path.ends_with("/sessions")))
            return {{"results", Json::array()}};
    } else if (service == "client-strings") {
        // Text only this player will read.
        Json strings = list("stringsToVerify");
        if (post && path == "/system/strings/validate" && strings.is_array()) {
            Json results = Json::array();
            for (usize i = 0; i < strings.size(); ++i)
                results.push_back({{"resultCode", 0}, {"offendingString", ""}});
            return {{"verifyStringResult", results}};
        }
    }
    return nullptr;
}
} // namespace

u32 live_request(const LiveRequest& request, LiveResponse& response) {
    if (!g_account.local_live_signed_in()) {
        response.body = "{}";
        return 401;
    }
    const auto& [method, url, body, if_match, if_none_match, range] = request;
    if (url.starts_with("https://achievements."))
        return achievement_request(method.c_str(), url.c_str(), (const u8*)body.data(), body.size(),
                                   response.body);
    std::string_view rest = url;
    rest.remove_prefix(sizeof("https://") - 1);
    usize slash = rest.find('/');
    std::string_view service = rest.substr(0, rest.find('.'));
    std::string_view path = slash == rest.npos ? "/" : rest.substr(slash);
    if (service == "titlestorage")
        return title_storage_request(request, path, response);
    path = path.substr(0, path.find('?'));
    Json json = Json::parse(body, nullptr, false);
    Json result = rest.substr(0, slash).ends_with(".playfabapi.com") ? playfab(path, json)
                                                                     : answer(method, service, path, json);
    response.body = result.is_null() ? "{}" : result.dump(-1, ' ', false, Json::error_handler_t::replace);
    return result.is_null() ? 404 : 200;
}

// [1, sequence, resource] subscribes and [2, sequence, subscription] ends it. Nothing here ever
// changes, so no events follow.
std::string live_activity_message(const std::string& message) {
    if (!g_account.local_live_signed_in())
        return {};
    Json request = Json::parse(message, nullptr, false);
    if (!request.is_array() || request.size() < 3 || !request[0].is_number_unsigned() ||
        !request[1].is_number_unsigned())
        return {};
    if (request[0] == 2)
        return Json::array({2, request[1], 0}).dump();
    if (request[0] != 1 || !request[2].is_string())
        return {};
    static std::atomic<u32> subscriptions;
    u32 id = ++subscriptions;
    Json data = Json::object();
    if (request[2].get_ref<const std::string&>().starts_with(
            "https://sessiondirectory.xboxlive.com/connections/")) {
        char connection[37];
        snprintf(connection, sizeof(connection), "00000000-0000-4000-8000-%012x", id);
        data["ConnectionId"] = connection;
    }
    return Json::array({1, request[1], 0, id, data}).dump();
}
