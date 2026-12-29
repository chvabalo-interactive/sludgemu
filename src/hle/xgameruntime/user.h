#pragma once

#include "hle/xgameruntime/host_account.h"

enum class AccountKind { Offline, Microsoft, XboxProfile, NativeGdk };

struct ProfileImage {
    const u8* png;
    u32 size;
};

// A launch pins exactly one provider. Only NativeGdk has title-service capabilities.
struct AccountProvider {
    AccountKind kind;
    HostAccount native;
    u64 local_xuid;
    char tags[4][101];
    ProfileImage pictures[4];
    wchar_t microsoft_folder[69];
    volatile LONG state;
    bool native_session() const { return kind == AccountKind::NativeGdk; }
    // The offline player or the launcher's Xbox profile: both have an XUID and a gamertag, and neither has
    // credentials for the title, so live.h serves them. A Microsoft account alone has no Xbox identity.
    bool local_live() const { return kind == AccountKind::Offline || kind == AccountKind::XboxProfile; }
    bool local_live_signed_in() const { return local_live() && state == 0; }
};
extern AccountProvider g_account;
bool xuser_read_profile(HANDLE pipe);
void xuser_name_offline(const wchar_t* name);
bool xuser_read_selector(HANDLE pipe, u64* selected);
HRESULT xuser_sign_in(const wchar_t* exe_dir, const char* title_id, u64 selected = 0, SignInStage* failure = nullptr);
// Immutable after startup. Player one owns the virtual keyboard controller.
struct LocalPlay {
    u32 players = 1;
    u16 port = 0; // zero delegates to the host preference
    // --kbm: the title gets the keyboard and mouse as such. Otherwise it sees neither, and the keyboard plays
    // the gamepad.
    bool kbm = false;
};
extern LocalPlay g_local_play;
// Zero players requests the CLI's environment defaults instead of desktop settings.
bool local_play_configure(u32 players, u32 port, bool kbm);
void xuser_gamepad_changed(const u8* device_id, bool connected);
struct TaskQueue;
constexpr NetworkHint offline_hint = {1, 0, 0, true}; // initialized, no connectivity, unknown cost
HRESULT network_subscribe(TaskQueue* queue, void* context, NetworkChanged* callback, u64* token);
bool network_unsubscribe(u64 token, bool wait);
HRESULT port_subscribe(TaskQueue* queue, void* context, PortChanged* callback, u64* token);
bool port_unsubscribe(u64 token, bool wait);
HRESULT local_network(const LocalNetwork** api);
NetworkHint host_connectivity();
void xuser_notify_change(u64 local_id, u32 event);

// Stable ID for the offline profile only. Native sign-in uses the account's own XUID.
// The value is the one other compatibility layers use: titles keep saves per user ID (and may store it
// in them), so saves move between layers unchanged.
#define LOCAL_USER_XUID 0x0009000000000001ull

struct SaveOwner {
    wchar_t folder[69];
};
HRESULT xuser_save_owner(const void* user, SaveOwner* owner);
bool xuser_is_local(const void* user);
bool local_user_handle(const void* user);
