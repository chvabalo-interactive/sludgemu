#include "test.h"

#include <windows.h>
#include <nlohmann/json.hpp>

#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/achievement_art.h"
#include "hle/xgameruntime/xbl.h"
#include "hle/xgameruntime/user.h"

int g_failures;
AccountProvider g_account = {AccountKind::XboxProfile, {}, 77}; // a signed-in player, not the offline one
using Json = nlohmann::json;

int main() {
    wchar_t temp[MAX_PATH], folder[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, temp) || !GetTempFileNameW(temp, L"ach", 0, folder) ||
        !DeleteFileW(folder) || !CreateDirectoryW(folder, nullptr))
        return 1;
    std::wstring dir = std::wstring(folder) + L"\\";
    auto state = dir + L"progress.000000000000004D.json";
    auto catalog = dir + L"definitions.json";
    const std::string user = std::to_string(g_account.local_xuid);
    const std::string base = "https://achievements.xboxlive.com/users/xuid(" + user + ")/achievements";
    std::string response;
    auto post = [&](const std::string& changes, u32 title = 42) {
        std::string body = R"({"action":"progressUpdate","serviceConfigId":"abc","titleId":)" +
                           std::to_string(title) + ",\"userId\":\"" + user + "\",\"achievements\":[" + changes + "]}";
        return achievement_request("POST", (base + "/abc/update").c_str(), (const u8*)body.data(),
                                   body.size(), response);
    };
    const char* unlock = R"({"id":"1","percentComplete":100})";
    Achievement toast;
    std::vector<Achievement> list;
    u64 revision = 0;
    CHECK(achievements_init(dir.c_str(), 42));
    CHECK(post(unlock, 43) == 400);
    CHECK(post(R"({"id":"1","percentComplete":100},{"id":"2","percentComplete":101})") == 400);
    CHECK(!achievements_pending());
    CHECK(post(R"({"id":"1","percentComplete":70})") == 200);
    CHECK(post(R"({"id":"1","percentComplete":10})") == 200);
    achievements_snapshot(list, revision);
    CHECK(list.size() == 1 && list[0].progress == 70 && list[0].name == "Achievement #1");
    CHECK(list.size() == 1 && list[0].medal == Medal::Unranked);
    CHECK(!achievements_take_toast(toast));
    FILE* f = _wfopen(catalog.c_str(), L"wb");
    if (!f)
        return 1;
    fputs(R"({"serviceConfigId":"abc","achievements":[{"id":"1","name":"First steps","score":10,"rare":true},)"
          R"({"id":"2","name":"Hidden","secret":true}]})", f);
    fclose(f);
    CHECK(achievements_init(dir.c_str(), 42));
    CHECK(achievement_request("GET", (base + "?titleId=42").c_str(), nullptr, 0, response) == 200);
    Json data = Json::parse(response, nullptr, false);
    CHECK(data.is_object() && data["achievements"][0]["progression"]["requirements"][0]["current"] == "70");
    CHECK(SetFileAttributesW(state.c_str(), FILE_ATTRIBUTE_READONLY));
    CHECK(post(unlock) == 500);
    CHECK(!achievements_pending());
    CHECK(SetFileAttributesW(state.c_str(), FILE_ATTRIBUTE_NORMAL));
    CHECK(post(unlock) == 200);
    CHECK(post(unlock) == 200);
    CHECK(achievements_take_toast(toast) && toast.name == "First steps" && toast.score == 10 && toast.unlocked);
    CHECK(toast.rare && toast.medal == Medal::Bronze);
    CHECK(!achievements_take_toast(toast));
    CHECK(achievements_init(dir.c_str(), 42));
    CHECK(post(unlock) == 200);
    CHECK(!achievements_pending());
    // A second profile sees the same catalog but not the first profile's progress, even after restart.
    g_account.local_xuid = 78;
    CHECK(achievements_init(dir.c_str(), 42));
    achievements_snapshot(list, revision);
    CHECK(list.size() == 2 && !list[0].progress && !list[1].progress);
    CHECK(achievement_request("GET", (base + "?titleId=42").c_str(), nullptr, 0, response) == 404);
    g_account.local_xuid = 77;
    CHECK(achievements_init(dir.c_str(), 42));
    achievements_snapshot(list, revision);
    CHECK(list.size() == 2 && list[0].unlocked == toast.unlocked && list[1].secret && !list[1].progress);
    CHECK(list.size() == 2 && list[0].rare && !list[1].rare);
    auto view = Json::parse(achievements_launcher_json(false));
    CHECK(view["source"] == "manual" && view["items"][1]["name"] == "Secret achievement" &&
          view["items"][1]["description"] == "Hidden until unlocked");
    CHECK(achievement_request("GET", (base + "?titleId=42&unlockedOnly=true").c_str(), nullptr, 0, response) == 200);
    data = Json::parse(response, nullptr, false);
    CHECK(data.is_object() && data["achievements"].size() == 1 && data["achievements"][0]["progressState"] == "Achieved");
    CHECK(achievement_request("GET", (base + "/abc/1").c_str(), nullptr, 0, response) == 200);
    CHECK(achievement_request("GET", (base + "?titleId=420").c_str(), nullptr, 0, response) == 404);
    CHECK(achievement_request("GET", "https://achievements.xboxlive.com/users/xuid(2)/achievements?titleId=42",
                              nullptr, 0, response) == 404);
    Json tiers = Json::array();
    for (int points : {0, 1, 19, 20, 49, 50, 99, 100})
        tiers.push_back({{"id", std::to_string(points)}, {"name", "Boundary"}, {"score", points}});
    tiers.push_back({{"id", "override"}, {"name", "Override"}, {"score", 10}, {"tier", "gold"}});
    tiers.push_back({{"id", "none"}, {"name", "No score"}});
    auto load_tiers = [&] {
        FILE* file = _wfopen(catalog.c_str(), L"wb");
        if (!file)
            return false;
        fputs(Json{{"achievements", tiers}}.dump().c_str(), file);
        return fclose(file) == 0 && achievements_init(dir.c_str(), 42);
    };
    CHECK(load_tiers());
    achievements_snapshot(list, revision);
    const Medal expected[] = {Medal::Unranked, Medal::Bronze, Medal::Bronze, Medal::Silver, Medal::Silver,
                              Medal::Gold, Medal::Gold, Medal::Platinum, Medal::Gold, Medal::Unranked};
    CHECK(list.size() == ARRAY_COUNT(expected));
    for (usize i = 0; i < std::min(list.size(), ARRAY_COUNT(expected)); ++i)
        CHECK(list[i].medal == expected[i]);
    CHECK(list.size() > 8 && list[8].score == 10 && list[1].unlocked == toast.unlocked);
    CHECK(list.size() > 7 && !list[7].rare);
    tiers[0]["rare"] = "true";
    CHECK(!load_tiers());
    tiers[0].erase("rare");
    tiers[0]["tier"] = "invalid";
    CHECK(!load_tiers());

    // A provider's unlocked state must never award points to the local player.
    Json rows = Json::parse(R"([
        {"id":"2","serviceConfigId":"ABC","titleAssociations":[{"id":42}],"name":"Second",
         "description":"You did it","lockedDescription":"Do it","isSecret":false,"progressState":"Achieved",
         "rewards":[{"type":"InApp","value":"1"},{"type":"Gamerscore","value":"35"}],
         "rarity":{"currentCategory":"Rare","currentPercentage":1.25}},
        {"id":"1","serviceConfigId":"ABC","name":"First","description":"Done","isSecret":true,
         "rewards":[{"type":"Gamerscore","value":"15"}],
         "rarity":{"currentCategory":"Common","currentPercentage":75.2}}])");
    Json page = {{"achievements", Json::array({rows[0]})},
                 {"pagingInfo", {{"continuationToken", "page2"}, {"totalRecords", 2}}}};
    std::string token;
    Json pages = Json::array();
    CHECK(xbl_page(page, pages, token) && token == "page2");
    page["achievements"] = Json::array({rows[1]});
    page["pagingInfo"]["continuationToken"] = nullptr;
    CHECK(xbl_page(page, pages, token) && token.empty() && pages == rows);
    page["achievements"] = Json::array({rows[1]});
    Json incomplete = Json::array();
    CHECK(!xbl_page(page, incomplete, token) && incomplete.empty());
    page["achievements"] = nullptr;
    CHECK(!xbl_page(page, incomplete, token));
    // A title without achievements has an empty catalog, but an empty page of a longer list is an error.
    Json imported;
    page["achievements"] = Json::array();
    CHECK(!xbl_page(page, incomplete, token));
    page["pagingInfo"]["totalRecords"] = 0;
    CHECK(!xbl_page(page, pages, token));
    CHECK(xbl_page(page, incomplete, token) && xbl_catalog(42, incomplete, imported) &&
          imported["achievements"].empty());
    const std::string url = "https://images-eds-ssl.xboxlive.com/image?asset=2";
    CHECK(!xbl_icon_url("https://images-eds-ssl.xboxlive.com.example.org/icon"));
    CHECK(!xbl_icon_url(url + "\r\nInjected: value"));
    rows[0]["mediaAssets"] = Json::array({{{"type", "Icon"}, {"url", "http://localhost/icon"}},
                                          {{"type", "Icon"}, {"url", url}}});
    rows[1]["mediaAssets"] = Json::array({{{"type", "Icon"}, {"url", url}}});
    CHECK(xbl_catalog(42, rows, imported));
    CHECK(!imported["achievements"][0].contains("progressState"));
    CHECK(imported["achievements"][0]["iconUrl"] == url && imported["achievements"][1]["iconUrl"] == url);
    // The old unqualified cache may hold another language; only the en-US file is read.
    auto legacy = dir + L"openxbl.json";
    f = _wfopen(legacy.c_str(), L"wb");
    if (!f)
        return 1;
    fputs(R"({"titleId":42,"serviceConfigId":"abc","achievements":[)"
          R"({"id":"1","name":"Первый шаг","description":"Начало","score":15}]})", f);
    CHECK(fclose(f) == 0);
    CHECK(DeleteFileW(catalog.c_str()));
    CHECK(achievements_init(dir.c_str(), 42));
    achievements_snapshot(list, revision);
    CHECK(list.size() == 1 && list[0].name == "Achievement #1" && list[0].progress == 100 && list[0].unlocked != 0);
    view = Json::parse(achievements_launcher_json(false));
    CHECK(view["source"] == "offline" && view["items"][0]["name"] == "Achievement #1");
    auto cache = dir + L"openxbl.en-US.json";
    f = _wfopen(cache.c_str(), L"wb");
    if (!f)
        return 1;
    fputs(imported.dump().c_str(), f);
    CHECK(fclose(f) == 0);
    CHECK(achievements_init(dir.c_str(), 42));
    achievements_snapshot(list, revision);
    CHECK(list.size() == 2 && list[1].name == "First" && list[1].unlocked == toast.unlocked &&
          !list[1].rare && list[1].score == 15);
    CHECK(list.size() == 2 && !list[0].progress && list[0].locked_description == "Do it");
    view = Json::parse(achievements_launcher_json(false));
    CHECK(view["source"] == "cache" && view["items"][0]["description"] == "Do it" &&
          view["items"][0]["score"] == 35 && view["items"][0]["rarity"] == 1.25 &&
          view["items"][1]["unlocked"] == toast.unlocked);
    CHECK(!view["items"][0].contains("icon"));
    const auto icon = xbl_icon_path(dir.c_str(), url);
    // Two red pixels. Exercise the same local file in both the overlay and launcher.
    constexpr u8 png[] = {137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,0,0,0,2,0,0,0,1,8,2,0,0,0,
                          123,64,232,221,0,0,0,12,73,68,65,84,120,156,99,252,207,0,2,0,6,8,1,1,90,207,6,
                          72,0,0,0,0,73,69,78,68,174,66,96,130};
    f = _wfopen(icon.c_str(), L"wb");
    if (!f)
        return 1;
    CHECK(fwrite(png, 1, sizeof(png), f) == sizeof(png));
    CHECK(!fclose(f));
    u8 pixel[4]{};
    CHECK(achievement_pixels(icon.c_str(), pixel, 1, 1, 4));
    CHECK(pixel[0] == 255 && !pixel[1] && !pixel[2] && pixel[3] == 255);
    imported["achievements"][0]["secret"] = true;
    f = _wfopen(cache.c_str(), L"wb");
    if (!f)
        return 1;
    fputs(imported.dump().c_str(), f);
    CHECK(!fclose(f));
    CHECK(achievements_init(dir.c_str(), 42));
    view = Json::parse(achievements_launcher_json(false));
    CHECK(!view["items"][0].contains("icon") && view["items"][1]["icon"] ==
          "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADElEQVR4nGP8zwACAAYIAQFazwZIAAAAAElFTkSuQmCC");
    CHECK(!achievements_pending());
    CHECK(achievement_request("GET", (base + "/abc/2").c_str(), nullptr, 0, response) == 200);
    data = Json::parse(response, nullptr, false);
    CHECK(data.is_object() && data["achievements"][0]["rarity"]["currentPercentage"] == 1.25 &&
          data["achievements"][0]["rewards"][0]["value"] == "35");
    CHECK(post(R"({"id":"2","percentComplete":100})") == 200);
    CHECK(achievements_take_toast(toast) && toast.name == "Second" && toast.description == "You did it" &&
          toast.rare && toast.rarity_percent == 1.25 && toast.score == 35);
    view = Json::parse(achievements_launcher_json(false));
    CHECK(view["items"][0]["icon"] == view["items"][1]["icon"]);
    CHECK(!achievements_pending());
    CHECK(post(R"({"id":"2","percentComplete":100},{"id":"3","percentComplete":100},)"
               R"({"id":"3","percentComplete":100},{"id":"4","percentComplete":100})") == 200);
    CHECK(post(R"({"id":"4","percentComplete":100})") == 200);
    CHECK(achievements_take_toast(toast) && toast.id == "3" && toast.name == "Achievement #3" &&
          !toast.rare && toast.rarity_percent < 0 && !toast.score);
    CHECK(achievements_take_toast(toast) && toast.id == "4");
    CHECK(!achievements_pending() && !achievements_take_toast(toast));
    CHECK(DeleteFileW(icon.c_str()));
    CHECK(!xbl_catalog(43, rows, imported));
    rows[1]["id"] = "2";
    CHECK(!xbl_catalog(42, rows, imported));
    rows[1]["id"] = "1";
    rows[1].erase("rarity");
    CHECK(xbl_catalog(42, rows, imported));
    CHECK(imported["achievements"][0]["rare"] == true && !imported["achievements"][1].contains("rarityPercent"));
    rows[0]["rarity"]["currentPercentage"] = 101;
    CHECK(!xbl_catalog(42, rows, imported));
    rows[0].erase("rarity");
    rows[1]["serviceConfigId"] = "other";
    CHECK(!xbl_catalog(42, rows, imported));
    rows[1]["serviceConfigId"] = "ABC";
    rows[0]["rewards"][1]["value"] = "35g";
    CHECK(!xbl_catalog(42, rows, imported));
    // Metadata-only progress reads stay independent of the connected Xbox account/catalog.
    auto offline = dir + L"progress.json";
    const std::string msa_owner = "MSA-" + std::string(64, 'A');
    auto msa = dir + L"progress." + std::wstring(msa_owner.begin(), msa_owner.end()) + L".json";
    for (auto entry : {std::pair{offline, "17"}, std::pair{msa, "29"}}) {
        f = _wfopen(entry.first.c_str(), L"wb");
        if (!f)
            return 1;
        fprintf(f, R"({"serviceConfigId":"abc","progress":{"1":{"percent":%s,"unlocked":0}}})", entry.second);
        CHECK(!fclose(f));
    }
    auto progress_for = [&](const std::string& folder) {
        CHECK(achievements_init_for_owner(dir.c_str(), 42, folder));
        auto view = Json::parse(achievements_launcher_json(false, true));
        CHECK(view["identityProtocol"] == 1);
        for (auto& item : view["items"])
            if (item["id"] == "1")
                return item["progress"].get<u32>();
        return 0u;
    };
    CHECK(progress_for("0009000000000001") == 17);
    CHECK(progress_for(msa_owner) == 29);
    CHECK(progress_for("000000000000004D") == 100);
    CHECK(!valid_achievement_owner("../progress.json") && !valid_achievement_owner("0000000000000000"));
    CHECK(!valid_achievement_owner("MSA-" + std::string(64, 'X')));
    DeleteFileW(offline.c_str());
    DeleteFileW(msa.c_str());
    DeleteFileW(cache.c_str());
    DeleteFileW(legacy.c_str());
    DeleteFileW(state.c_str());
    RemoveDirectoryW(folder);
    printf("Local achievements: %d failures\n", g_failures);
    return g_failures;
}
