#include "hle/xgameruntime/xbl.h"

#include <charconv>
#include <nlohmann/json.hpp>
#include <unordered_set>

namespace {
using Json = nlohmann::json;

bool text(const Json& value, usize limit) {
    if (!value.is_string())
        return false;
    auto& s = value.get_ref<const std::string&>();
    return s.size() <= limit && s.find('\0') == s.npos;
}

bool identifier(const Json& value) {
    return text(value, 128) && !value.get_ref<const std::string&>().empty() &&
           value.get_ref<const std::string&>().find_first_of("\r\n") == std::string::npos;
}

bool points(const Json& value, u32& out) {
    if (value.is_number_unsigned() && value <= UINT32_MAX) {
        out = value.get<u32>();
        return true;
    }
    if (!text(value, 10))
        return false;
    auto& s = value.get_ref<const std::string&>();
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, out);
    return result.ec == std::errc{} && result.ptr == end;
}

bool score(const Json& row, u32& out) {
    if (row.contains("gamerscore"))
        return points(row["gamerscore"], out);
    if (!row.contains("rewards") || !row["rewards"].is_array())
        return false;
    for (auto& reward : row["rewards"]) {
        if (reward.contains("type") && reward["type"] == "Gamerscore")
            return reward.contains("value") && points(reward["value"], out);
    }
    return true; // Non-Gamerscore rewards and zero-point achievements.
}

bool matches_title(const Json& row, u32 title_id) {
    if (row.contains("titleId") && row["titleId"] != title_id && row["titleId"] != std::to_string(title_id))
        return false;
    if (!row.contains("titleAssociations"))
        return true;
    for (auto& assoc : row["titleAssociations"])
        if (assoc.contains("id") && (assoc["id"] == title_id || assoc["id"] == std::to_string(title_id)))
            return true;
    return false;
}
} // namespace

bool xbl_icon_url(const std::string& url) {
    if (!url.starts_with(xbl_icon_origin) || url.size() > 4096)
        return false;
    for (unsigned char c : url)
        if (c <= ' ' || c >= 127 || c == '\\' || c == '#')
            return false;
    return true;
}

std::wstring xbl_icon_path(const wchar_t* dir, const std::string& url) {
    // Stable FNV-1a cache key. Changed artwork URLs cannot reuse an old thumbnail.
    u64 hash = 0xcbf29ce484222325ull;
    for (unsigned char c : url)
        hash = (hash ^ c) * 0x100000001b3ull;
    wchar_t file[40];
    swprintf_s(file, L"icon-%016llx.img", (unsigned long long)hash);
    return std::wstring(dir) + file;
}

bool xbl_page(Json& response, Json& rows, std::string& next) {
    if (!response.is_object() || !response["achievements"].is_array())
        return false;
    auto& page = response["achievements"];
    auto& paging = response["pagingInfo"];
    next.clear();
    if (!paging.is_null()) {
        if (!paging.is_object())
            return false;
        auto& token = paging["continuationToken"];
        if (!token.is_null()) {
            if (!text(token, 2048))
                return false;
            next = token.get<std::string>();
        }
        auto& total = paging["totalRecords"];
        if (next.empty() && !total.is_null() && total != rows.size() + page.size())
            return false;
    }
    if (page.empty() && (!rows.empty() || !next.empty())) // Only a title without achievements has an empty page.
        return false;
    for (auto& row : page)
        rows.push_back(std::move(row));
    return true;
}

bool xbl_catalog(u32 title_id, const Json& definitions, Json& catalog) {
    if (!title_id || !definitions.is_array())
        return false;
    std::unordered_set<std::string> ids;
    Json entries = Json::array();
    std::string service;
    for (const auto& row : definitions) {
        if (!row.contains("id") || !identifier(row["id"]) || !matches_title(row, title_id) ||
            !row.contains("name") || !identifier(row["name"]) ||
            !row.contains("description") || !text(row["description"], 8192) ||
            !row.contains("serviceConfigId") || !identifier(row["serviceConfigId"]) ||
            !row.contains("isSecret") || !row["isSecret"].is_boolean())
            return false;
        auto id = row["id"].get<std::string>();
        if (!ids.insert(id).second) // Reject duplicate IDs, including across page boundaries.
            return false;
        if (service.empty())
            service = row["serviceConfigId"].get<std::string>();
        if (row["serviceConfigId"] != service)
            return false;
        u32 value = 0;
        if (!score(row, value))
            return false;
        Json entry = {{"id", id}, {"name", row["name"]}, {"description", row["description"]},
                      {"secret", row["isSecret"]}, {"score", value}};
        if (row.contains("mediaAssets") && row["mediaAssets"].is_array()) {
            for (const auto& asset : row["mediaAssets"]) {
                if (asset.contains("type") && asset["type"] == "Icon" && asset.contains("url") &&
                    asset["url"].is_string() && xbl_icon_url(asset["url"].get_ref<const std::string&>())) {
                    entry["iconUrl"] = asset["url"];
                    break;
                }
            }
        }
        if (row.contains("lockedDescription") && !row["lockedDescription"].is_null()) {
            if (!text(row["lockedDescription"], 8192))
                return false;
            entry["lockedDescription"] = row["lockedDescription"];
        }
        if (row.contains("rarity") && !row["rarity"].is_null()) {
            auto& rarity = row["rarity"];
            if (!rarity.is_object())
                return false;
            if (rarity.contains("currentCategory"))
                entry["rare"] = rarity["currentCategory"] == "Rare";
            if (rarity.contains("currentPercentage") && !rarity["currentPercentage"].is_null()) {
                auto& percent = rarity["currentPercentage"];
                if (!percent.is_number() || percent < 0 || percent > 100)
                    return false;
                entry["rarityPercent"] = percent;
            }
        }
        entries.push_back(std::move(entry));
    }
    // SCIDs are GUIDs; the local service uses the lowercase form in routes and progress files.
    for (char& c : service)
        if (c >= 'A' && c <= 'F')
            c += 'a' - 'A';
    catalog = {{"titleId", title_id}, {"serviceConfigId", service}, {"mediaAssetsImported", true},
               {"achievements", std::move(entries)}};
    return true;
}
