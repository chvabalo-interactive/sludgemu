#include "hle/xgameruntime/user.h"
#include "hle/xgameruntime/live.h"

#include <stdlib.h>
#include <string.h>

// The launcher writes one length-prefixed SMU1 snapshot on an inherited anonymous pipe.
// This is local display/save data, never proof of title authorization. Only the GDK can
// populate the native table. Do not accept file paths, URLs or credentials here.
static bool read_exact(HANDLE pipe, void* dest, DWORD size) {
    auto* out = (u8*)dest;
    while (size) {
        DWORD n;
        if (!ReadFile(pipe, out, size, &n, nullptr) || !n)
            return false;
        size -= n;
        out += n;
    }
    return true;
}

// Explicit native sign-in needs only a selector, never the browser session. The host
// runtime authenticates that user independently after verifying the registered title.
bool xuser_read_selector(HANDLE pipe, u64* selected) {
    DWORD size;
    u64 id;
    if (GetFileType(pipe) != FILE_TYPE_PIPE || !read_exact(pipe, &size, sizeof(size)) ||
        size != sizeof(id) || !read_exact(pipe, &id, sizeof(id)) || !id || id == LOCAL_USER_XUID)
        return false;
    *selected = id;
    return true;
}

static bool decode_profile(const u8* bytes, u32 length, AccountProvider* out, wchar_t* event_name) {
    if (length < 44 || memcmp(bytes, "SMU1", 4))
        return false;
    constexpr wchar_t prefix[] = L"Local\\sludgemu.SignOut.";
    memcpy(event_name, prefix, sizeof(prefix));
    for (u32 i = 0; i < 32; ++i) {
        u8 c = bytes[4 + i];
        if (!(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f'))
            return false;
        event_name[ARRAY_COUNT(prefix) - 1 + i] = c;
    }
    memcpy(&out->local_xuid, bytes + 36, sizeof(u64));
    if (out->local_xuid == LOCAL_USER_XUID)
        return false; // never alias the legacy offline partition
    if (!out->local_xuid) {
        if (length != 76)
            return false;
        out->kind = AccountKind::Microsoft;
        constexpr wchar_t hex[] = L"0123456789ABCDEF";
        memcpy(out->microsoft_folder, L"MSA-", 4 * sizeof(wchar_t));
        for (u32 i = 0; i < 32; ++i) {
            out->microsoft_folder[4 + i * 2] = hex[bytes[44 + i] >> 4];
            out->microsoft_folder[5 + i * 2] = hex[bytes[44 + i] & 15];
        }
        return true;
    }
    out->kind = AccountKind::XboxProfile;
    constexpr u32 capacities[] = {16, 97, 15, 101};
    u32 pos = 44;
    for (u32 part = 0; part < 8; ++part) {
        if (length - pos < 4)
            return false;
        u32 n;
        memcpy(&n, bytes + pos, sizeof(n));
        pos += 4;
        if (n > length - pos)
            return false;
        const u8* value = bytes + pos;
        if (part < 4) {
            if (n >= capacities[part] || (!part && !n) || memchr(value, 0, n) ||
                (n && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char*)value, n, nullptr, 0)))
                return false;
            memcpy(out->tags[part], value, n);
        } else if (n) {
            constexpr u32 sizes[] = {64, 208, 424, 1080};
            u32 edge = _byteswap_ulong(sizes[part - 4]);
            if (n < 33 || memcmp(value, "\x89PNG\r\n\x1a\n\0\0\0\rIHDR", 16) ||
                memcmp(value + 16, &edge, 4) || memcmp(value + 20, &edge, 4))
                return false;
            out->pictures[part - 4] = {value, n};
        }
        pos += n;
    }
    return pos == length;
}

static void CALLBACK signed_out(void*, BOOLEAN) {
    // The local session has one user. Old handles may still be queried, never rebound.
    InterlockedExchange(&g_account.state, 1);
    live_sign_out();
    xuser_notify_change(1, 1); // SigningOut
    InterlockedExchange(&g_account.state, 2);
    xuser_notify_change(1, 2); // SignedOut also unpairs the virtual controller
}

bool xuser_read_profile(HANDLE pipe) {
    DWORD size;
    if (g_account.kind != AccountKind::Offline || GetFileType(pipe) != FILE_TYPE_PIPE ||
        !read_exact(pipe, &size, sizeof(size)) || size < 44 || size > 8 * 1024 * 1024)
        return false;
    u8* buffer = (u8*)malloc(size);
    AccountProvider next = {};
    wchar_t event_name[64] = {};
    if (!buffer || !read_exact(pipe, buffer, size) || !decode_profile(buffer, size, &next, event_name)) {
        free(buffer);
        return false;
    }
    HANDLE event = CreateEventW(nullptr, TRUE, FALSE, event_name);
    if (!event) {
        free(buffer);
        return false;
    }
    // The event and any picture views live for the guest process, including pending async results.
    g_account = next;
    HANDLE wait;
    if (!RegisterWaitForSingleObject(&wait, event, signed_out, nullptr, INFINITE, WT_EXECUTEONLYONCE)) {
        CloseHandle(event);
        free(buffer);
        return false; // startup must abort before exposing this provider
    }
    if (next.kind == AccountKind::Microsoft)
        free(buffer);
    return true;
}
