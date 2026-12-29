#pragma once

#include <string>
#include <vector>

#include "common/types.h"

// Local display categories, independent of Xbox network rarity.
enum class Medal { Unranked, Bronze, Silver, Gold, Platinum };

struct Achievement {
    std::string id, name, description;
    u32 score = 0, progress = 0;
    bool secret = false;
    u64 unlocked = 0; // UTC Unix seconds, zero while locked
    Medal medal = Medal::Unranked;
    bool rare = false;
    double rarity_percent = -1; // Unknown is distinct from 0% of players.
    std::string locked_description;
    std::wstring icon_path;
};

// Initialize before starting the title. dir is its private data directory with a trailing backslash.
// selected_xuid is for the launcher's metadata-only child; normal title startup uses its pinned account.
bool achievements_init(const wchar_t* dir, u32 title_id, u64 selected_xuid = 0);
u32 achievements_title_id();
// For the launcher's metadata-only child, before starting any title threads.
std::string achievements_launcher_json(bool lookup_requested);
void achievements_snapshot(std::vector<Achievement>& out, u64& version);
bool achievements_take_toast(Achievement& out);
bool achievements_pending();

// The achievements service (see live.h).
u32 achievement_request(const char* method, const char* url, const u8* body, usize size, std::string& response);

// XGameUi requests are consumed by the presenter, never by the title's calling thread.
u32 achievements_position();
bool achievements_take_open();
