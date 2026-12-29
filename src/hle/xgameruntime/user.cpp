// XUser: local users, sign-in and privileges.

#include "hle/xgameruntime/runtime_api.h"

#include <mmdeviceapi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/thread_slot.h"
#include "hle/input/gameinput.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/live.h"
#include "hle/xgameruntime/task_queue.h"
#include "hle/xgameruntime/user.h"

// --- audio endpoints -------------------------------------------------------------------------------
//
// A user's default audio endpoints are the devices for voice chat (their headset on console). Here
// they are the host's default communication devices. Endpoint IDs are host device IDs, which titles
// hand to the host's audio APIs unchanged.

enum AudioEndpointKind : u32 {
    ENDPOINT_COMMUNICATION_RENDER = 0,
    ENDPOINT_COMMUNICATION_CAPTURE = 1,
};

#define ENDPOINT_ID_MAX 56 // UTF-16 code units, terminator included

struct EndpointQuery {
    EDataFlow flow;
    wchar_t id[ENDPOINT_ID_MAX];
    HRESULT hr;
};

// On a thread of its own, so its COM apartment can't clash with the calling title thread's.
static DWORD WINAPI query_endpoint(void* param) {
    EndpointQuery* q = (EndpointQuery*)param;
    q->hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(q->hr))
        return 0;
    IMMDeviceEnumerator* devices = nullptr;
    IMMDevice* device = nullptr;
    wchar_t* id = nullptr;
    q->hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&devices));
    if (SUCCEEDED(q->hr))
        q->hr = devices->GetDefaultAudioEndpoint(q->flow, eCommunications, &device);
    if (SUCCEEDED(q->hr))
        q->hr = device->GetId(&id);
    if (SUCCEEDED(q->hr)) {
        if (wcslen(id) < ENDPOINT_ID_MAX)
            wcscpy(q->id, id);
        else
            q->hr = HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    }
    CoTaskMemFree(id);
    if (device)
        device->Release();
    if (devices)
        devices->Release();
    CoUninitialize();
    return 0;
}

static HRESULT WINAPI XUserGetDefaultAudioEndpointUtf16(RuntimeSelf, u64 user, u32 kind, usize capacity,
                                                        wchar_t* endpoint, usize* used) {
    if (!endpoint || kind > ENDPOINT_COMMUNICATION_CAPTURE)
        return E_INVALIDARG;
    EndpointQuery q = {};
    q.flow = kind == ENDPOINT_COMMUNICATION_RENDER ? eRender : eCapture;
    q.hr = E_FAIL;
    HANDLE thread = CreateThread(nullptr, 0, query_endpoint, &q, 0, nullptr);
    if (!thread)
        return E_OUTOFMEMORY;
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    if (FAILED(q.hr)) {
        // No such device (nothing plugged in, say): titles treat that as no endpoint.
        LOG_I("xgr", "XUserGetDefaultAudioEndpointUtf16(user %llu, kind %u): none (0x%08lx)", user, kind,
              (unsigned long)q.hr);
        return q.hr;
    }
    usize n = wcslen(q.id) + 1;
    if (capacity < n)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(endpoint, q.id, n * sizeof(wchar_t));
    if (used)
        *used = n;
    return S_OK;
}

struct RegistrationToken {
    u64 value;
};

// Default device changes aren't reported yet; titles keep the endpoint they asked for.
static HRESULT WINAPI XUserRegisterForDefaultAudioEndpointUtf16Changed(RuntimeSelf, void* queue,
                                                                       void* context, void* callback,
                                                                       RegistrationToken* token) {
    if (!callback || !token)
        return E_INVALIDARG;
    static volatile LONG64 next = 0;
    token->value = (u64)InterlockedIncrement64(&next);
    LOG_W_ONCE("xgr", "default audio endpoint changes are not reported yet");
    return S_OK;
}

static bool WINAPI XUserUnregisterForDefaultAudioEndpointUtf16Changed(RuntimeSelf, RegistrationToken token,
                                                                      bool wait) {
    return true;
}

// --- the local user ----------------------------------------------------------------------------------
//
// Only startup selects the backend. Signing out never silently selects the offline profile.
AccountProvider g_account = {AccountKind::Offline, {}, LOCAL_USER_XUID, {"Player", "Player", "", "Player"}};

// The offline profile goes by the host user's name, cut to whole characters that fit every gamertag
// component: a modern gamertag holds 12 characters and a classic one 15 bytes.
void xuser_name_offline(const wchar_t* name) {
    char tag[16]; // the classic component's capacity, terminator included
    int bytes = 0;
    for (u32 chars = 0; *name && chars < 12; ++chars) {
        int units = IS_HIGH_SURROGATE(name[0]) && IS_LOW_SURROGATE(name[1]) ? 2 : 1;
        int n = WideCharToMultiByte(CP_UTF8, 0, name, units, tag + bytes, (int)sizeof(tag) - 1 - bytes, nullptr,
                                    nullptr);
        if (!n)
            break;
        bytes += n;
        name += units;
    }
    if (g_account.kind != AccountKind::Offline || !bytes)
        return;
    tag[bytes] = 0;
    for (u32 part : {0u, 1u, 3u})
        memcpy(g_account.tags[part], tag, bytes + 1);
}

static ThreadSlot g_callback_hold;
static constexpr u64 LOCAL_USER_LOCAL_ID = 1;
static u64 g_pad_user = LOCAL_USER_LOCAL_ID;
static SRWLOCK g_change_lock = SRWLOCK_INIT;
static void associate_pad(u64 local_id, u64 removing = 0);

HRESULT xuser_sign_in(const wchar_t* exe_dir, const char* title_id, u64 selected, SignInStage* failure) {
    if (failure)
        *failure = SignInStage::Guest;
    if (g_account.kind != AccountKind::Offline)
        return HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED);
    if (!_strnicmp(title_id, "0x", 2))
        title_id += 2;
    usize digits = strspn(title_id, "0123456789abcdefABCDEF");
    if (!digits || digits > 8 || title_id[digits])
        return E_INVALIDARG;
    u32 expected = (u32)strtoul(title_id, nullptr, 16);
    if (!expected)
        return E_INVALIDARG;

    if (failure)
        *failure = SignInStage::Provider;
    wchar_t path[MAX_PATH];
    int n = _snwprintf(path, ARRAY_COUNT(path), L"%s\\sludgemu_account.dll", exe_dir);
    if (n < 0 || (usize)n >= ARRAY_COUNT(path))
        return HRESULT_FROM_WIN32(ERROR_FILENAME_EXCED_RANGE);
    HMODULE module = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module)
        return HRESULT_FROM_WIN32(GetLastError());
    auto sign_in = (AccountSignIn)GetProcAddress(module, "sludge_account_sign_in");
    HostAccount account = {};
    account.stage = SignInStage::Provider;
    HRESULT hr = sign_in ? sign_in(expected, &account, sizeof(account), xuser_notify_change, selected)
                         : HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
    if (SUCCEEDED(hr) && account.xuid == LOCAL_USER_XUID) {
        account.shutdown();
        account.stage = SignInStage::UserMismatch;
        hr = E_ACCESSDENIED;
    }
    if (FAILED(hr)) {
        if (failure)
            *failure = account.stage;
        FreeLibrary(module);
        return hr;
    }
    // Like the process queue, the host session lives until ExitProcess. Native completions may
    // still reference the DLL after the guest releases its last handle.
    g_callback_hold.init();
    AcquireSRWLockExclusive(&g_change_lock);
    g_pad_user = account.initial_local_id;
    g_account.native = account;
    g_account.kind = AccountKind::NativeGdk;
    ReleaseSRWLockExclusive(&g_change_lock);
    return S_OK;
}

#define E_GAMEUSER_USER_NOT_FOUND ((HRESULT)0x89245104L)
#define E_GAMEUSER_FAILED_TO_RESOLVE ((HRESULT)0x89245107L)
#define E_GAMEUSER_FAILED_TO_GET_TOKEN ((HRESULT)0x89245111L)

#define E_GAMEUSER_SIGNED_OUT ((HRESULT)0x89245101L)
#define E_GAMEUSER_RESOLVE_USER_ISSUE_REQUIRED ((HRESULT)0x89245102L)
enum UserAgeGroup : u32 { USER_AGE_ADULT = 3 };

using UserHandle = AccountUser*;
// Local handles share the immutable launch identity; they cannot become a different user.
static UserHandle const profile_user = (UserHandle)&g_account;

// Guest handles name seats, not devices. A controller can reconnect without retargeting a
// handle or acquiring the primary user's Xbox identity. Only the device mapping is mutable.
struct LocalSeat {
    u8 device[32];
    bool connected;
    bool selected;
};
static LocalSeat g_seats[3];

static UserHandle seat_handle(u32 index) {
    return (UserHandle)&g_seats[index];
}

static u32 local_id_of(const void* user) {
    if (user == profile_user)
        return LOCAL_USER_LOCAL_ID;
    for (u32 slot = 2; slot <= g_local_play.players; ++slot)
        if (user == seat_handle(slot - 2))
            return slot;
    return 0;
}

bool xuser_is_local(const void* user) {
    return g_account.native_session() ? g_account.native.valid((UserHandle)user) : local_id_of(user) != 0;
}

HRESULT xuser_save_owner(const void* user, SaveOwner* owner) {
    u64 id = g_account.local_xuid;
    if (g_account.native_session()) {
        HRESULT hr = g_account.native.id((UserHandle)user, false, &id);
        if (FAILED(hr))
            return hr;
        if (!id || id == LOCAL_USER_XUID)
            return E_ACCESSDENIED;
    } else {
        if (local_id_of(user) > 1)
            return E_ACCESSDENIED; // transient guests have no independent Xbox save provider
        if (user != profile_user && (user || g_account.kind != AccountKind::Offline))
            return E_INVALIDARG;
        if (g_account.state)
            return E_GAMEUSER_SIGNED_OUT;
        if (g_account.kind == AccountKind::Microsoft) {
            memcpy(owner->folder, g_account.microsoft_folder, sizeof(owner->folder));
            return S_OK;
        }
    }
    _snwprintf(owner->folder, ARRAY_COUNT(owner->folder), L"%016llX", id);
    return S_OK;
}

bool local_user_handle(const void* user) {
    return g_account.local_live_signed_in() && user == profile_user;
}

// What requests to the local service carry. It isn't checked and is no credential, but titles take an
// empty token for a failed sign-in.
static const char k_live_token[] = "XBL3.0 x=0;local";

template <typename Char> struct TokenResult {
    usize token_size, signature_size; // byte counts; terminators included
    const Char* token;
    const Char* signature;
};

template <typename Char>
static TokenResult<Char>* token_result_at(void* buffer) {
    return (TokenResult<Char>*)ALIGN_UP((uptr)buffer, alignof(TokenResult<Char>));
}

template <typename Char>
static HRESULT CALLBACK live_token_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        if (!g_account.local_live_signed_in())
            return E_GAMEUSER_SIGNED_OUT;
        // The guest supplies byte storage, which need not be aligned. Reserve padding and give
        // the result caller the same aligned pointer that this provider writes.
        XAsyncComplete(nullptr, data->async, S_OK,
                       alignof(TokenResult<Char>) - 1 + sizeof(TokenResult<Char>) +
                           sizeof(k_live_token) * sizeof(Char));
        break;
    case XASYNC_OP_GET_RESULT: {
        auto* result = token_result_at<Char>(data->buffer);
        Char* token = (Char*)(result + 1);
        for (usize i = 0; i < sizeof(k_live_token); ++i)
            token[i] = (Char)k_live_token[i];
        *result = {sizeof(k_live_token) * sizeof(Char), 0, token, token + sizeof(k_live_token) - 1};
        break;
    }
    default:
        break;
    }
    return S_OK;
}

static HRESULT WINAPI XUserDuplicateHandle(RuntimeSelf, UserHandle user, UserHandle* duplicated) {
    if (!duplicated)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.duplicate(user, duplicated);
    if (!local_id_of(user))
        return E_INVALIDARG;
    *duplicated = user;
    return S_OK;
}

static void WINAPI XUserCloseHandle(RuntimeSelf, UserHandle user) {
    if (g_account.native_session())
        g_account.native.close(user);
}

static s32 WINAPI XUserCompare(RuntimeSelf, UserHandle a, UserHandle b) {
    if (g_account.native_session())
        return g_account.native.compare(a, b);
    return a == b ? 0 : (a < b ? -1 : 1);
}

static HRESULT WINAPI XUserGetMaxUsers(RuntimeSelf, u32* max_users) {
    if (!max_users)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.max_users(max_users);
    *max_users = g_local_play.players;
    return S_OK;
}

static const char k_add_user_identity[] = "XUserAddAsync";
static const char k_choose_guest[] = "Choose local guest";
static const char k_add_by_id_identity[] = "XUserAddByIdWithUiAsync";

static HRESULT CALLBACK add_user_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        if (!data->context || g_account.state)
            return E_GAMEUSER_USER_NOT_FOUND;
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(UserHandle));
        return S_OK;
    case XASYNC_OP_GET_RESULT:
        if (data->context == k_choose_guest) {
            // Commit selection only when the caller consumes a successful result. Concurrent
            // requests cannot claim the same available controller and cancellation loses no seat.
            UserHandle chosen = profile_user;
            AcquireSRWLockExclusive(&g_change_lock);
            for (u32 i = 0; i + 1 < g_local_play.players; ++i) {
                if (g_seats[i].connected && !g_seats[i].selected) {
                    chosen = seat_handle(i);
                    g_seats[i].selected = true;
                    break;
                }
            }
            ReleaseSRWLockExclusive(&g_change_lock);
            *(UserHandle*)data->buffer = chosen;
        } else {
            *(UserHandle*)data->buffer = (UserHandle)data->context;
        }
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XUserAddAsync(RuntimeSelf, u32 options, XAsyncBlock* async) {
    constexpr u32 silent = 1, guests = 2, default_ui = 4;
    if ((options & ~(silent | guests | default_ui)) || ((options & silent) && options != silent))
        return E_INVALIDARG;
    if (g_account.native_session())
        return async_begin_account(async, k_add_user_identity, {AccountCall::Add, options});
    bool choose = (options & guests) && !(options & default_ui) && g_local_play.players > 1;
    return XAsyncBegin(nullptr, async, choose ? (void*)k_choose_guest : profile_user,
                       k_add_user_identity, k_add_user_identity, add_user_provider);
}

static HRESULT added_user(XAsyncBlock* async, const void* identity, UserHandle* user) {
    if (!user)
        return E_INVALIDARG;
    *user = nullptr;
    HRESULT hr = XAsyncGetResult(nullptr, async, identity, sizeof(UserHandle), user, nullptr);
    if (SUCCEEDED(hr) && *user && g_account.native_session()) {
        u64 local_id;
        if (SUCCEEDED(g_account.native.id(*user, true, &local_id)))
            associate_pad(local_id);
    }
    return hr;
}

static HRESULT WINAPI XUserAddResult(RuntimeSelf, XAsyncBlock* async, UserHandle* user) {
    return added_user(async, k_add_user_identity, user);
}

static HRESULT WINAPI XUserAddByIdWithUiAsync(RuntimeSelf, u64 id, XAsyncBlock* async) {
    // An invite names a specific account. Never substitute the default user for another XUID.
    if (g_account.native_session()) {
        AccountRequest request = {AccountCall::AddById};
        request.xuid = id;
        return async_begin_account(async, k_add_by_id_identity, request);
    }
    UserHandle user = id && id == g_account.local_xuid ? profile_user : nullptr;
    return XAsyncBegin(nullptr, async, user, k_add_by_id_identity, k_add_by_id_identity, add_user_provider);
}

static HRESULT WINAPI XUserAddByIdWithUiResult(RuntimeSelf, XAsyncBlock* async, UserHandle* user) {
    return added_user(async, k_add_by_id_identity, user);
}

struct UserLocalId {
    u64 value;
};

static HRESULT WINAPI XUserGetLocalId(RuntimeSelf, UserHandle user, UserLocalId* id) {
    if (!xuser_is_local(user) || !id)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.id(user, true, &id->value);
    id->value = local_id_of(user);
    return S_OK;
}

static HRESULT WINAPI XUserFindUserByLocalId(RuntimeSelf, UserLocalId id, UserHandle* user) {
    if (!user)
        return E_INVALIDARG;
    *user = nullptr;
    if (g_account.native_session())
        return g_account.native.find(id.value, true, user);
    if (!id.value || id.value > g_local_play.players || g_account.state)
        return E_GAMEUSER_USER_NOT_FOUND;
    *user = id.value == LOCAL_USER_LOCAL_ID ? profile_user : seat_handle((u32)id.value - 2);
    return S_OK;
}

static HRESULT WINAPI XUserGetId(RuntimeSelf, UserHandle user, u64* id) {
    if (!xuser_is_local(user) || !id)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.id(user, false, id);
    if (g_account.state)
        return E_GAMEUSER_SIGNED_OUT;
    if (user != profile_user || !g_account.local_xuid)
        return E_GAMEUSER_RESOLVE_USER_ISSUE_REQUIRED;
    *id = g_account.local_xuid;
    return S_OK;
}

static HRESULT WINAPI XUserFindUserById(RuntimeSelf, u64 id, UserHandle* user) {
    if (!user)
        return E_INVALIDARG;
    *user = nullptr;
    if (g_account.native_session())
        return g_account.native.find(id, false, user);
    if (!id || id != g_account.local_xuid || g_account.state)
        return E_GAMEUSER_USER_NOT_FOUND;
    *user = profile_user;
    return S_OK;
}

static HRESULT WINAPI XUserGetIsGuest(RuntimeSelf, UserHandle user, bool* guest) {
    if (!xuser_is_local(user) || !guest)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.guest(user, guest);
    *guest = user != profile_user;
    return S_OK;
}

static HRESULT WINAPI XUserGetState(RuntimeSelf, UserHandle user, u32* state) {
    if (!xuser_is_local(user) || !state)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.state(user, state);
    *state = (u32)g_account.state;
    return S_OK;
}

// Only the offline gamertag is a single short name without a suffix.
static HRESULT WINAPI XUserGetGamertag(RuntimeSelf, UserHandle user, u32 component, usize size,
                                       char* gamertag, usize* used) {
    if (!xuser_is_local(user) || !gamertag || component > 3)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.gamertag(user, component, size, gamertag, used);
    if (g_account.state)
        return E_GAMEUSER_SIGNED_OUT;
    static const char* const guest_names[] = {"Player 2", "Player 3", "Player 4"};
    const char* name = user == profile_user ? g_account.tags[component]
                       : component == 2 ? "" : guest_names[local_id_of(user) - 2];
    if ((user == profile_user && g_account.kind == AccountKind::Microsoft) || (component != 2 && !*name))
        return E_GAMEUSER_RESOLVE_USER_ISSUE_REQUIRED;
    usize bytes = strlen(name) + 1;
    if (size < bytes)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(gamertag, name, bytes);
    if (used)
        *used = bytes;
    return S_OK;
}

static HRESULT WINAPI XUserGetAgeGroup(RuntimeSelf, UserHandle user, u32* group) {
    if (!xuser_is_local(user) || !group)
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.age(user, group);
    *group = user == profile_user && g_account.kind == AccountKind::Offline ? USER_AGE_ADULT : 0;
    return S_OK;
}

// The local profile's privileges are the local Xbox Live service's to give (live.h). They open nothing
// else: other services still want a token, which it can't get. Other accounts need the network's decision.
static bool local_privileges(UserHandle user) {
    return local_user_handle(user ? user : profile_user);
}

static bool valid_privilege_request(UserHandle user, u32 options, u32 privilege) {
    constexpr u32 all_users = 1;
    return (xuser_is_local(user) || (!user && options == all_users)) && options <= all_users &&
           privilege && privilege <= 255;
}

static HRESULT WINAPI XUserCheckPrivilege(RuntimeSelf, UserHandle user, u32 options, u32 privilege, bool* has,
                                          u32* deny_reason) {
    if (!has || !valid_privilege_request(user, options, privilege))
        return E_INVALIDARG;
    if (g_account.native_session())
        return g_account.native.privilege(user, options, privilege, has, deny_reason);
    *has = local_privileges(user);
    if (deny_reason)
        *deny_reason = *has ? 0 : 0xffffffffu; // None, Unknown
    if (*has)
        return S_OK;
    LOG_W_ONCE("xgr", "XUserCheckPrivilege: privileges need Xbox sign-in; denied offline");
    return HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE);
}

static HRESULT CALLBACK resolve_privilege(XAsyncBlock*) {
    LOG_W_ONCE("xgr", "XUserResolvePrivilegeWithUiAsync: privileges need Xbox sign-in; not resolved offline");
    return E_GAMEUSER_FAILED_TO_RESOLVE;
}

static HRESULT WINAPI XUserResolvePrivilegeWithUiAsync(RuntimeSelf, UserHandle user, u32 options,
                                                       u32 privilege, XAsyncBlock* async) {
    if (!valid_privilege_request(user, options, privilege))
        return E_INVALIDARG;
    if (g_account.native_session()) {
        AccountRequest request = {AccountCall::ResolvePrivilege, options, privilege};
        request.user = user;
        return async_begin_account(async, (void*)&XUserResolvePrivilegeWithUiAsync, request);
    }
    XAsyncWork* resolved = [](XAsyncBlock*) -> HRESULT { return S_OK; };
    return XAsyncRun(nullptr, async, local_privileges(user) ? resolved : resolve_privilege);
}

static HRESULT WINAPI resolve_ui_result(RuntimeSelf, XAsyncBlock* async) {
    return XAsyncGetStatus(nullptr, async, false);
}

static bool WINAPI XUserIsStoreUser(RuntimeSelf, UserHandle user) {
    return g_account.native_session() ? g_account.native.store(user) :
           g_account.kind == AccountKind::Offline && user == profile_user;
}

// Local sign-in provides no credential for services outside this process. Report this through the
// operation's queue, not as a failure to start. No request strings or body survive the call.
static HRESULT CALLBACK token_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        LOG_W_ONCE("xgr", "XUserGetTokenAndSignatureAsync: tokens need Xbox sign-in; refused offline");
        return E_GAMEUSER_FAILED_TO_GET_TOKEN;
    default:
        return S_OK;
    }
}

template <typename Char> struct TokenHeader {
    const Char* name;
    const Char* value;
};

template <typename Char>
static HRESULT WINAPI XUserGetTokenAndSignatureAsync(RuntimeSelf, UserHandle user, u32 options,
                                                     const Char* method, const Char* url, usize header_count,
                                                     const TokenHeader<Char>* headers, usize body_size,
                                                     const void* body, XAsyncBlock* async) {
    constexpr u32 valid_options = 1 | 2; // ForceRefresh, AllUsers
    if (!xuser_is_local(user) || (options & ~valid_options) || !method || !*method || !url || !*url ||
        (header_count && !headers) || (body_size && !body))
        return E_INVALIDARG;
    for (usize i = 0; i < header_count; ++i) {
        if (!headers[i].name || !headers[i].value)
            return E_INVALIDARG;
    }
    if (g_account.native_session()) {
        auto call = sizeof(Char) == 1 ? AccountCall::Token : AccountCall::TokenWide;
        return async_begin_account(async, (void*)&XUserGetTokenAndSignatureAsync<Char>,
                                   {call, options, 0, method, url, header_count, headers, body_size, body, user});
    }
    auto provider = token_provider;
    if (local_user_handle(user) && live_url(url))
        provider = live_token_provider<Char>;
    return XAsyncBegin(nullptr, async, nullptr, (void*)&XUserGetTokenAndSignatureAsync<Char>,
                       "XUserGetTokenAndSignatureAsync", provider);
}

template <typename Char>
static HRESULT WINAPI XUserGetTokenAndSignatureResult(RuntimeSelf, XAsyncBlock* async, usize size,
                                                      void* buffer, void** result, usize* used) {
    auto identity = (void*)&XUserGetTokenAndSignatureAsync<Char>;
    if (g_account.native_session())
        return async_account_result(async, identity, size, buffer, used, result);
    if (!result || (size && !buffer))
        return E_INVALIDARG;
    *result = nullptr;
    usize required = 0;
    if (SUCCEEDED(XAsyncGetResultSize(nullptr, async, &required)) && !required) {
        if (used)
            *used = 0;
        return E_INVALIDARG; // the result, if any, was already retrieved
    }
    HRESULT hr = XAsyncGetResult(nullptr, async, identity, size, buffer, used);
    if (SUCCEEDED(hr)) {
        *result = token_result_at<Char>(buffer);
        if (used)
            *used = (u8*)*result - (u8*)buffer + sizeof(TokenResult<Char>) +
                    sizeof(k_live_token) * sizeof(Char);
    }
    return hr;
}

static HRESULT CALLBACK profile_picture(XAsyncOp op, const XAsyncProviderData* data) {
    auto* picture = (const ProfileImage*)data->context;
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        if (g_account.state)
            return E_GAMEUSER_SIGNED_OUT;
        XAsyncComplete(nullptr, data->async, S_OK, picture->size);
        break;
    case XASYNC_OP_GET_RESULT:
        memcpy(data->buffer, picture->png, picture->size);
        break;
    default: break;
    }
    return S_OK;
}

static HRESULT WINAPI XUserGetGamerPictureAsync(RuntimeSelf, UserHandle user, u32 size, XAsyncBlock* async) {
    if (!xuser_is_local(user) || !async || size > 3)
        return E_INVALIDARG;
    if (!g_account.native_session()) {
        ProfileImage& picture = g_account.pictures[size];
        if (user != profile_user || !picture.size)
            return HRESULT_FROM_WIN32(ERROR_NOT_FOUND);
        return XAsyncBegin(nullptr, async, &picture, (void*)&XUserGetGamerPictureAsync,
                           "XUserGetGamerPictureAsync", profile_picture);
    }
    AccountRequest request = {AccountCall::Picture, size};
    request.user = user;
    return async_begin_account(async, (void*)&XUserGetGamerPictureAsync, request);
}

static HRESULT WINAPI XUserGetGamerPictureResult(RuntimeSelf, XAsyncBlock* async, usize size,
                                                 void* buffer, usize* used) {
    if (!buffer)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, (void*)&XUserGetGamerPictureAsync, size, buffer, used);
}

template <typename Char>
static HRESULT WINAPI XUserResolveIssueWithUiAsync(RuntimeSelf, UserHandle user, const Char* url,
                                                   XAsyncBlock* async) {
    if (!xuser_is_local(user) || !async)
        return E_INVALIDARG;
    if (!g_account.native_session()) {
        LOG_W_ONCE("xgr", "XUserResolveIssueWithUiAsync: needs Xbox sign-in; refused offline");
        return HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE);
    }
    auto call = sizeof(Char) == 1 ? AccountCall::ResolveIssue : AccountCall::ResolveIssueWide;
    AccountRequest request = {call, 0, 0, nullptr, url};
    request.user = user;
    return async_begin_account(async, (void*)&XUserResolveIssueWithUiAsync<Char>, request);
}

// Queued events carry the token, not a pointer to title data. Unregister can retire a subscription
// without waiting for a manual port to drain. Only callbacks already executing keep it alive.
using ChangeCallback = void CALLBACK(void*, UserLocalId, u32);
struct DeviceAssociation {
    u8 device_id[32];
    UserLocalId old_user;
    UserLocalId new_user;
};
using DeviceCallback = void CALLBACK(void*, const DeviceAssociation*);
struct ActiveChange {
    ActiveChange* next;
    DWORD thread;
};
enum class Watch { User, Connectivity, Port };
struct Subscription {
    Subscription* next;
    u64 token;
    TaskQueue* queue;
    void* context;
    ChangeCallback* callback;
    DeviceCallback* device;
    ActiveChange* running;
    NetworkChanged* network;
    PortChanged* port;
    Watch kind;
    u64 network_token;
};
// Windows only grants a deferral during its SigningOut callback. Guest callbacks run later
// on their own queues, so share the native deferral until every delivery and guest hold ends.
struct SignOutHold {
    volatile LONG refs;
    void* native;
};

static HRESULT WINAPI XUserGetSignOutDeferral(RuntimeSelf, SignOutHold** out) {
    if (!out)
        return E_INVALIDARG;
    *out = g_account.native_session() ? (SignOutHold*)g_callback_hold.get() : nullptr;
    if (!*out)
        return (HRESULT)0x89245103L; // E_GAMEUSER_DEFERRAL_NOT_AVAILABLE
    InterlockedIncrement(&(*out)->refs);
    return S_OK;
}

static void WINAPI XUserCloseSignOutDeferralHandle(RuntimeSelf, SignOutHold* hold) {
    if (hold && !InterlockedDecrement(&hold->refs)) {
        g_account.native.close_deferral(hold->native);
        free(hold);
    }
}

static bool WINAPI XUserIsSignOutPresent(RuntimeSelf) {
    return g_account.native_session() && g_account.native.sign_out_present();
}

static HRESULT WINAPI XUserSignOutAsync(RuntimeSelf self, UserHandle user, XAsyncBlock* async) {
    if (!xuser_is_local(user) || !async)
        return E_INVALIDARG;
    if (!XUserIsSignOutPresent(self)) {
        LOG_W_ONCE("xgr", "XUserSignOutAsync: only an Xbox sign-in session can sign out; not available");
        return E_NOTIMPL;
    }
    AccountRequest request = {AccountCall::SignOut};
    request.user = user;
    return async_begin_account(async, (void*)&XUserSignOutAsync, request);
}

struct ChangeDelivery {
    ChangeDelivery* next;
    TaskQueue* queue;
    u64 token;
    u64 local_id;
    u32 event;
    SignOutHold* hold;
    u64 old_id;
    union {
        NetworkHint hint;
        u8 device_id[32];
    };
};
static CONDITION_VARIABLE g_change_idle = CONDITION_VARIABLE_INIT;
static Subscription* g_changes;
static u64 g_next_change;

static Subscription** find_change(u64 token) {
    Subscription** link = &g_changes;
    while (*link && (*link)->token != token)
        link = &(*link)->next;
    return link;
}

static void retire_change(Subscription** link) {
    Subscription* sub = *link;
    *link = sub->next;
    task_queue_release(sub->queue);
    free(sub);
    WakeAllConditionVariable(&g_change_idle);
}

static void CALLBACK deliver_change(void* context, bool canceled) {
    ChangeDelivery delivery = *(ChangeDelivery*)context;
    free(context);
    AcquireSRWLockExclusive(&g_change_lock);
    Subscription* sub = *find_change(delivery.token);
    if (!canceled && sub && (sub->callback || sub->device || sub->network || sub->port)) {
        NetworkChanged* network = sub->network;
        PortChanged* port = sub->port;
        ChangeCallback* callback = sub->callback;
        DeviceCallback* device = sub->device;
        ActiveChange active = {sub->running, GetCurrentThreadId()};
        sub->running = &active;
        ReleaseSRWLockExclusive(&g_change_lock);
        uptr previous = 0;
        if (g_account.native_session()) {
            previous = g_callback_hold.get();
            g_callback_hold.set((uptr)delivery.hold);
        }
        if (port) {
            port(sub->context, (u16)delivery.event);
        } else if (network) {
            network(sub->context, &delivery.hint);
        } else if (device) {
            DeviceAssociation change = {{}, {delivery.old_id}, {delivery.local_id}};
            memcpy(change.device_id, delivery.device_id, sizeof(change.device_id));
            device(sub->context, &change);
        } else {
            callback(sub->context, {delivery.local_id}, delivery.event);
        }
        if (g_account.native_session())
            g_callback_hold.set(previous);
        AcquireSRWLockExclusive(&g_change_lock);
        ActiveChange** link = &sub->running;
        while (*link != &active)
            link = &(*link)->next;
        *link = active.next;
        if (!sub->running && !sub->callback && !sub->device && !sub->network && !sub->port)
            retire_change(find_change(delivery.token));
    }
    ReleaseSRWLockExclusive(&g_change_lock);
    XUserCloseSignOutDeferralHandle(nullptr, delivery.hold);
}

static ChangeDelivery* snapshot_change(Subscription* sub, ChangeDelivery* next, u64 id, u32 event, u64 old) {
    auto* p = (ChangeDelivery*)malloc(sizeof(ChangeDelivery));
    if (!p)
        FATAL("out of memory dispatching a user change");
    *p = {next, task_queue_acquire(sub->queue), sub->token, id, event, nullptr, old};
    if (sub->device)
        memcpy(p->device_id, gameinput_virtual_gamepad_id(), sizeof(p->device_id));
    return p;
}

// Submit outside the lock: dispatch may be immediate, including self-unregistration.
static void submit_changes(ChangeDelivery* pending, u32 event = 0) {
    SignOutHold* hold = nullptr;
    constexpr u32 signing_out = 1;
    // A guest subscription can only exist after the backend has been published.
    if (pending && event == signing_out && g_account.native_session()) {
        void* native;
        if (SUCCEEDED(g_account.native.deferral(&native))) {
            hold = (SignOutHold*)malloc(sizeof(SignOutHold));
            if (!hold)
                g_account.native.close_deferral(native);
            else {
                hold->refs = 1;
                hold->native = native;
            }
        }
    }
    while (pending) {
        ChangeDelivery* p = pending;
        pending = p->next;
        TaskQueue* queue = p->queue;
        if (hold) {
            InterlockedIncrement(&hold->refs);
            p->hold = hold;
        }
        if (FAILED(task_queue_submit(queue, TASK_PORT_COMPLETION, 0, p, deliver_change)))
            deliver_change(p, true);
        task_queue_release(queue);
    }
    XUserCloseSignOutDeferralHandle(nullptr, hold);
}

static void associate_pad(u64 local_id, u64 removing) {
    ChangeDelivery* pending = nullptr;
    AcquireSRWLockExclusive(&g_change_lock);
    if ((!local_id || !g_account.state) && local_id != g_pad_user && (!removing || removing == g_pad_user)) {
        for (Subscription* sub = g_changes; sub; sub = sub->next)
            if (sub->device)
                pending = snapshot_change(sub, pending, local_id, 0, g_pad_user);
        g_pad_user = local_id;
    }
    ReleaseSRWLockExclusive(&g_change_lock);
    submit_changes(pending);
}

static ChangeDelivery* seat_event(Subscription* sub, ChangeDelivery* next, u32 slot, bool connected) {
    auto* p = snapshot_change(sub, next, connected ? slot : 0, 0, connected ? 0 : slot);
    memcpy(p->device_id, g_seats[slot - 2].device, sizeof(p->device_id));
    return p;
}

void xuser_gamepad_changed(const u8* device_id, bool connected) {
    if (g_local_play.players == 1 || !memcmp(device_id, gameinput_virtual_gamepad_id(), 32))
        return;
    ChangeDelivery* pending = nullptr;
    AcquireSRWLockExclusive(&g_change_lock);
    u32 available = 0, slot = 0;
    for (u32 n = 2; n <= g_local_play.players; ++n) {
        const auto& seat = g_seats[n - 2];
        if (!seat.connected && !available)
            available = n;
        if (!memcmp(seat.device, device_id, 32)) {
            slot = n;
            break;
        }
    }
    if (!slot && connected)
        slot = available;
    if (slot && g_seats[slot - 2].connected != connected && !g_account.state) {
        auto& seat = g_seats[slot - 2];
        memcpy(seat.device, device_id, 32);
        seat.connected = connected;
        seat.selected = false;
        for (Subscription* sub = g_changes; sub; sub = sub->next)
            if (sub->device)
                pending = seat_event(sub, pending, slot, connected);
    }
    ReleaseSRWLockExclusive(&g_change_lock);
    submit_changes(pending);
}

void xuser_notify_change(u64 local_id, u32 event) {
    constexpr u32 signed_out = 2;
    ChangeDelivery* pending = nullptr;
    if (event == signed_out && local_id) {
        associate_pad(0, local_id);
        if (local_id == LOCAL_USER_LOCAL_ID && g_local_play.players > 1) {
            AcquireSRWLockExclusive(&g_change_lock);
            for (u32 n = 2; n <= g_local_play.players; ++n) {
                auto& seat = g_seats[n - 2];
                if (seat.connected) {
                    seat.connected = false;
                    for (auto* sub = g_changes; sub; sub = sub->next)
                        if (sub->device)
                            pending = seat_event(sub, pending, n, false);
                }
            }
            ReleaseSRWLockExclusive(&g_change_lock);
        }
    }
    AcquireSRWLockShared(&g_change_lock);
    for (Subscription* sub = g_changes; sub; sub = sub->next)
        if (sub->callback)
            pending = snapshot_change(sub, pending, local_id, event, 0);
    ReleaseSRWLockShared(&g_change_lock);
    submit_changes(pending, event);
}

static HRESULT register_change(TaskQueue* queue, void* context, ChangeCallback* callback,
                               DeviceCallback* device, RegistrationToken* token, NetworkChanged* network = nullptr,
                               PortChanged* port = nullptr) {
    if ((!callback && !device && !network && !port) || !token)
        return E_INVALIDARG;
    TaskQueue* target = task_queue_acquire(queue);
    if (!target)
        return E_INVALIDARG;
    Subscription* sub = (Subscription*)malloc(sizeof(Subscription));
    if (!sub) {
        task_queue_release(target);
        return E_OUTOFMEMORY;
    }
    AcquireSRWLockExclusive(&g_change_lock);
    Watch kind = port ? Watch::Port : network ? Watch::Connectivity : Watch::User;
    *sub = {g_changes, ++g_next_change, target, context, callback, device, nullptr, network, port, kind, 0};
    g_changes = sub;
    token->value = sub->token;
    ChangeDelivery* replay = nullptr;
    if (device) {
        for (u32 n = g_local_play.players; n > 1; --n)
            if (g_seats[n - 2].connected)
                replay = seat_event(sub, replay, n, true);
        if (g_pad_user)
            replay = snapshot_change(sub, replay, g_pad_user, 0, 0);
    }
    ReleaseSRWLockExclusive(&g_change_lock);
    submit_changes(replay);
    return S_OK;
}

static HRESULT WINAPI XUserRegisterForChangeEvent(RuntimeSelf, TaskQueue* queue, void* context,
                                                  ChangeCallback* callback, RegistrationToken* token) {
    return register_change(queue, context, callback, nullptr, token);
}

static void unwatch(Watch kind, u64 token) {
    const LocalNetwork* api;
    local_network(&api); // already initialized by registration
    if (kind == Watch::Port)
        api->unwatch(token);
    else
        api->unwatch_network(token);
}

static bool unregister_change(RegistrationToken token, bool wait, Watch kind) {
    u64 native = 0;
    AcquireSRWLockExclusive(&g_change_lock);
    Subscription** link = find_change(token.value);
    bool done = true;
    if (*link && (*link)->kind == kind) {
        (*link)->port = nullptr;
        native = (*link)->network_token;
        (*link)->network_token = 0;
        (*link)->network = nullptr;
        (*link)->callback = nullptr;
        (*link)->device = nullptr;
        for (auto* active = (*link)->running; active; active = active->next) {
            if (active->thread == GetCurrentThreadId())
                wait = false; // a callback cannot join itself
        }
        if (!(*link)->running) {
            retire_change(link);
        } else if (wait) {
            while (*find_change(token.value))
                SleepConditionVariableSRW(&g_change_idle, &g_change_lock, INFINITE, 0);
        } else {
            done = false;
        }
    }
    ReleaseSRWLockExclusive(&g_change_lock);
    if (native)
        unwatch(kind, native);
    return done;
}

static bool WINAPI XUserUnregisterForChangeEvent(RuntimeSelf, RegistrationToken token, bool wait) {
    return unregister_change(token, wait, Watch::User);
}

bool network_unsubscribe(u64 token, bool wait) {
    return unregister_change({token}, wait, Watch::Connectivity);
}

bool port_unsubscribe(u64 token, bool wait) {
    return unregister_change({token}, wait, Watch::Port);
}

// Pass only a registration number to the host. A late notification after unregister
// cannot dereference a retired subscription or guest context.
static void CALLBACK network_changed(void* key, const NetworkHint* hint) {
    ChangeDelivery* pending = nullptr;
    AcquireSRWLockShared(&g_change_lock);
    Subscription* sub = *find_change((u64)key);
    if (sub && sub->network) {
        pending = snapshot_change(sub, nullptr, 0, 0, 0);
        pending->hint = *hint;
    }
    ReleaseSRWLockShared(&g_change_lock);
    submit_changes(pending);
}

static void CALLBACK port_changed(void* key, u16 port) {
    AcquireSRWLockShared(&g_change_lock);
    Subscription* sub = *find_change((u64)key);
    ChangeDelivery* pending = sub && sub->port ? snapshot_change(sub, nullptr, 0, port, 0) : nullptr;
    ReleaseSRWLockShared(&g_change_lock);
    submit_changes(pending);
}

static HRESULT watch_changes(TaskQueue* queue, void* context, NetworkChanged* callback, PortChanged* port, u64* token) {
    if (!token || (!callback && !port))
        return E_INVALIDARG;
    Watch kind = port ? Watch::Port : Watch::Connectivity;
    RegistrationToken id;
    HRESULT hr = register_change(queue, context, nullptr, nullptr, &id, callback, port);
    if (FAILED(hr))
        return hr;
    *token = id.value;
    if (port && g_local_play.port) {
        port_changed((void*)id.value, g_local_play.port);
        return S_OK;
    }
    u64 native = 0;
    const LocalNetwork* api;
    hr = local_network(&api);
    if (SUCCEEDED(hr)) {
        hr = port ? api->watch((void*)id.value, port_changed, &native)
                  : api->watch_network((void*)id.value, network_changed, &native);
    } else if (!port && hr == E_NOTIMPL) {
        // shortcut: reports the state once, not later changes; NotifyNetworkConnectivityHintChange has them.
        NetworkHint hint = host_connectivity();
        network_changed((void*)id.value, &hint);
        return S_OK;
    }
    if (FAILED(hr)) {
        unregister_change(id, true, kind);
        *token = 0;
        return hr;
    }
    // Initial delivery can unregister inline before the native token is returned.
    AcquireSRWLockExclusive(&g_change_lock);
    Subscription* sub = *find_change(id.value);
    bool keep = sub && (sub->network || sub->port);
    if (keep)
        sub->network_token = native;
    ReleaseSRWLockExclusive(&g_change_lock);
    if (!keep)
        unwatch(kind, native);
    return S_OK;
}

HRESULT network_subscribe(TaskQueue* queue, void* context, NetworkChanged* callback, u64* token) {
    return watch_changes(queue, context, callback, nullptr, token);
}

HRESULT port_subscribe(TaskQueue* queue, void* context, PortChanged* callback, u64* token) {
    return watch_changes(queue, context, nullptr, callback, token);
}

// --- device association --------------------------------------------------------------------------

static HRESULT WINAPI XUserFindForDevice(RuntimeSelf self, const u8* device_id, UserHandle* user) {
    if (!device_id || !user)
        return E_INVALIDARG;
    *user = nullptr;
    AcquireSRWLockShared(&g_change_lock);
    u64 id = !memcmp(device_id, gameinput_virtual_gamepad_id(), 32) ? g_pad_user : 0;
    for (u32 n = 2; !id && n <= g_local_play.players; ++n)
        if (g_seats[n - 2].connected && !memcmp(device_id, g_seats[n - 2].device, 32))
            id = n;
    if (!id && g_local_play.kbm)
        id = g_pad_user; // the keyboard and mouse belong to player one
    ReleaseSRWLockShared(&g_change_lock);
    return id ? XUserFindUserByLocalId(self, {id}, user) : E_GAMEUSER_USER_NOT_FOUND;
}

static HRESULT WINAPI XUserRegisterForDeviceAssociationChanged(RuntimeSelf, TaskQueue* queue, void* context,
                                                               DeviceCallback* callback, RegistrationToken* token) {
    return register_change(queue, context, nullptr, callback, token);
}

static const char k_find_controller_identity[] = "XUserFindControllerForUserWithUiAsync";

static HRESULT CALLBACK find_controller_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, 32);
        return S_OK;
    case XASYNC_OP_GET_RESULT:
        if (!g_account.native_session() && (u64)data->context > 1) {
            AcquireSRWLockShared(&g_change_lock);
            const auto& seat = g_seats[(u64)data->context - 2];
            bool found = seat.connected;
            if (found)
                memcpy(data->buffer, seat.device, 32);
            ReleaseSRWLockShared(&g_change_lock);
            return found ? S_OK : HRESULT_FROM_WIN32(ERROR_DEVICE_NOT_CONNECTED);
        }
        associate_pad((u64)data->context);
        memcpy(data->buffer, gameinput_virtual_gamepad_id(), 32);
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XUserFindControllerForUserWithUiAsync(RuntimeSelf, UserHandle user,
                                                            XAsyncBlock* async) {
    if (!xuser_is_local(user) || !async)
        return E_INVALIDARG;
    if (g_account.state)
        return E_GAMEUSER_SIGNED_OUT;
    UserLocalId id;
    HRESULT hr = XUserGetLocalId(nullptr, user, &id);
    if (FAILED(hr))
        return hr;
    return XAsyncBegin(nullptr, async, (void*)id.value, k_find_controller_identity,
                       k_find_controller_identity, find_controller_provider);
}

static HRESULT WINAPI XUserFindControllerForUserWithUiResult(RuntimeSelf, XAsyncBlock* async,
                                                             u8* device_id) {
    if (!device_id)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_find_controller_identity, 32, device_id, nullptr);
}

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XUser_provider = {
    0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
static const GUID k_XUser_iids[] = {
    {0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}},
    {0xeb9bf948, 0x18dc, 0x4d82, {0xbb, 0xcc, 0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0}},
    {0x1bf2f8c5, 0xd507, 0x4e52, {0xbb, 0x05, 0xf7, 0x26, 0xd0, 0xe7, 0x11, 0x61}},
    {0x5131d685, 0x4394, 0x4ee6, {0x8c, 0x18, 0xbf, 0xb5, 0xd4, 0xae, 0xf1, 0xff}},
    {0x079415e3, 0x6727, 0x437f, {0x8e, 0x9d, 0x8f, 0x8f, 0x9b, 0x24, 0x39, 0xf7}},
    {0x26f3c674, 0xa2fe, 0x44fa, {0xb6, 0xc4, 0xa3, 0x23, 0xbc, 0x94, 0xff, 0x53}},
};
static const RuntimeMethod k_XUser_methods[] = {
    {3, "XUserDuplicateHandle", (void*)&XUserDuplicateHandle},
    {4, "XUserCloseHandle", (void*)&XUserCloseHandle},
    {5, "XUserCompare", (void*)&XUserCompare},
    {6, "XUserGetMaxUsers", (void*)&XUserGetMaxUsers},
    {7, "XUserAddAsync", (void*)&XUserAddAsync},
    {8, "XUserAddResult", (void*)&XUserAddResult},
    {9, "XUserGetLocalId", (void*)&XUserGetLocalId},
    {10, "XUserFindUserByLocalId", (void*)&XUserFindUserByLocalId},
    {11, "XUserGetId", (void*)&XUserGetId},
    {12, "XUserFindUserById", (void*)&XUserFindUserById},
    {13, "XUserGetIsGuest", (void*)&XUserGetIsGuest},
    {14, "XUserGetState", (void*)&XUserGetState},
    {16, "XUserGetGamerPictureAsync", (void*)&XUserGetGamerPictureAsync},
    {17, "XUserGetGamerPictureResultSize", (void*)&XAsyncGetResultSize},
    {18, "XUserGetGamerPictureResult", (void*)&XUserGetGamerPictureResult},
    {19, "XUserGetAgeGroup", (void*)&XUserGetAgeGroup},
    {20, "XUserCheckPrivilege", (void*)&XUserCheckPrivilege},
    {21, "XUserResolvePrivilegeWithUiAsync", (void*)&XUserResolvePrivilegeWithUiAsync},
    {22, "XUserResolvePrivilegeWithUiResult", (void*)&resolve_ui_result},
    {23, "XUserGetTokenAndSignatureAsync", (void*)&XUserGetTokenAndSignatureAsync<char>},
    {24, "XUserGetTokenAndSignatureResultSize", (void*)&XAsyncGetResultSize},
    {25, "XUserGetTokenAndSignatureResult", (void*)&XUserGetTokenAndSignatureResult<char>},
    {26, "XUserGetTokenAndSignatureUtf16Async", (void*)&XUserGetTokenAndSignatureAsync<wchar_t>},
    {27, "XUserGetTokenAndSignatureUtf16ResultSize", (void*)&XAsyncGetResultSize},
    {28, "XUserGetTokenAndSignatureUtf16Result", (void*)&XUserGetTokenAndSignatureResult<wchar_t>},
    {29, "XUserResolveIssueWithUiAsync", (void*)&XUserResolveIssueWithUiAsync<char>},
    {30, "XUserResolveIssueWithUiResult", (void*)&resolve_ui_result},
    {31, "XUserResolveIssueWithUiUtf16Async", (void*)&XUserResolveIssueWithUiAsync<wchar_t>},
    {32, "XUserResolveIssueWithUiUtf16Result", (void*)&resolve_ui_result},
    {33, "XUserRegisterForChangeEvent", (void*)&XUserRegisterForChangeEvent},
    {34, "XUserUnregisterForChangeEvent", (void*)&XUserUnregisterForChangeEvent},
    {35, "XUserGetSignOutDeferral", (void*)&XUserGetSignOutDeferral},
    {36, "XUserCloseSignOutDeferralHandle", (void*)&XUserCloseSignOutDeferralHandle},
    {37, "XUserAddByIdWithUiAsync", (void*)&XUserAddByIdWithUiAsync},
    {38, "XUserAddByIdWithUiResult", (void*)&XUserAddByIdWithUiResult},
    {39, "XUserGetMsaTokenSilentlyAsync", nullptr},
    {40, "XUserGetMsaTokenSilentlyResult", nullptr},
    {41, "XUserGetMsaTokenSilentlyResultSize", nullptr},
    {42, "XUserIsStoreUser", (void*)&XUserIsStoreUser},
    {43, "XUserPlatformRemoteConnectSetEventHandlers", nullptr},
    {44, "XUserPlatformRemoteConnectCancelPrompt", nullptr},
    {45, "XUserPlatformSpopPromptSetEventHandlers", nullptr},
    {46, "XUserPlatformSpopPromptComplete", nullptr},
    {47, "XUserIsSignOutPresent", (void*)&XUserIsSignOutPresent},
    {48, "XUserSignOutAsync", (void*)&XUserSignOutAsync},
    {49, "XUserSignOutResult", (void*)&resolve_ui_result},
};
extern const RuntimeApi g_runtime_api_XUser =
    RUNTIME_API("XUser", &k_XUser_provider, k_XUser_iids, k_XUser_methods);

static const GUID k_XUserGamertag_provider = {
    0x01acd177, 0x91f9, 0x4763, {0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0}};
static const GUID k_XUserGamertag_iids[] = {
    {0xcef4fac0, 0x7676, 0x4a94, {0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74}},
};
static const RuntimeMethod k_XUserGamertag_methods[] = {
    {3, "XUserGetGamertag", (void*)&XUserGetGamertag},
};
extern const RuntimeApi g_runtime_api_XUserGamertag =
    RUNTIME_API("XUserGamertag", &k_XUserGamertag_provider, k_XUserGamertag_iids, k_XUserGamertag_methods);

static const GUID k_XUserDevice_provider = {
    0x7d824997, 0x10dc, 0x45ab, {0x86, 0xb7, 0x27, 0x37, 0x76, 0x7c, 0x0b, 0xf1}};
static const GUID k_XUserDevice_iids[] = {
    {0x0cc6a956, 0xe7e1, 0x4fdf, {0x93, 0x41, 0x9d, 0x5d, 0xa6, 0x49, 0xeb, 0xc8}},
};
static const RuntimeMethod k_XUserDevice_methods[] = {
    {3, "XUserFindForDevice", (void*)&XUserFindForDevice},
    {4, "XUserRegisterForDeviceAssociationChanged", (void*)&XUserRegisterForDeviceAssociationChanged},
    {5, "XUserUnregisterForDeviceAssociationChanged", (void*)&XUserUnregisterForChangeEvent},
    {6, "XUserGetDefaultAudioEndpointUtf16", (void*)&XUserGetDefaultAudioEndpointUtf16},
    {7, "XUserRegisterForDefaultAudioEndpointUtf16Changed",
     (void*)&XUserRegisterForDefaultAudioEndpointUtf16Changed},
    {8, "XUserUnregisterForDefaultAudioEndpointUtf16Changed",
     (void*)&XUserUnregisterForDefaultAudioEndpointUtf16Changed},
    {9, "XUserFindControllerForUserWithUiAsync", (void*)&XUserFindControllerForUserWithUiAsync},
    {10, "XUserFindControllerForUserWithUiResult", (void*)&XUserFindControllerForUserWithUiResult},
};
extern const RuntimeApi g_runtime_api_XUserDevice =
    RUNTIME_API("XUserDevice", &k_XUserDevice_provider, k_XUserDevice_iids, k_XUserDevice_methods);
