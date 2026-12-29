// Carries the title's Xbox Live requests to live_services.cpp. WinHTTP itself stays the client, so its
// callbacks, buffering and WebSocket support behave as titles expect; only the address changes.
#include "hle/xgameruntime/live.h"

#include <winsock2.h>
#include <windows.h>
#include <bcrypt.h>
#include <wincrypt.h>
#include <winhttp.h>

#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "common/log.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/user.h"

namespace {
constexpr usize k_max_request = 16 * 1024 * 1024;

INIT_ONCE g_start = INIT_ONCE_STATIC_INIT;
SOCKET g_listener = INVALID_SOCKET;
INTERNET_PORT g_port;
// An unguessable route prefix separates casual loopback clients; this is not a security sandbox.
std::string g_key;

std::mutex g_client_lock;
std::unordered_set<SOCKET> g_clients;

enum class HttpKind { Unknown, Session, Connection, Request };
struct HttpHandle {
    HttpKind kind = HttpKind::Unknown;
    bool secure = false; // original SECURE_DEFAULTS on a session relaxed only for loopback
    bool local = false;
    std::wstring host; // original service host for a local connection
};
std::mutex g_handle_lock;
std::unordered_map<HINTERNET, HttpHandle> g_handles;

HttpHandle http_handle(HINTERNET handle) {
    std::lock_guard guard(g_handle_lock);
    auto it = g_handles.find(handle);
    return it == g_handles.end() ? HttpHandle{} : it->second;
}

void remember_handle(HINTERNET handle, HttpHandle info) {
    if (!handle)
        return;
    std::lock_guard guard(g_handle_lock);
    if (info.secure || info.local)
        g_handles[handle] = std::move(info);
    else
        g_handles.erase(handle);
}

std::string narrow(const wchar_t* text) {
    std::string out;
    for (; text && *text; ++text)
        out += *text < 128 ? (char)*text : '?';
    return out;
}

bool targets_service_host(std::string_view host) {
    if (!host.empty() && host.back() == '.')
        host.remove_suffix(1);
    for (std::string_view domain : {".xboxlive.com", ".playfabapi.com"}) {
        // The apex does not have a local implementation, but should also fail closed. Match the
        // suffix before validating the labels, so a non-ASCII/invalid subdomain cannot escape routing.
        if ((host.size() == domain.size() - 1 &&
             !_strnicmp(host.data(), domain.data() + 1, host.size())) ||
            (host.size() > domain.size() &&
             !_strnicmp(host.data() + host.size() - domain.size(), domain.data(), domain.size())))
            return true;
    }
    return false;
}

std::string service_host(std::string_view text) {
    if (!text.empty() && text.back() == '.')
        text.remove_suffix(1);
    std::string host(text);
    for (char& c : host) {
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '-'))
            return {};
    }
    for (std::string_view domain : {".xboxlive.com", ".playfabapi.com"})
        if (host.size() > domain.size() && host.ends_with(domain))
            return host;
    return {};
}

struct Socket {
    SOCKET s;
    std::string buffer; // received, not consumed yet
    ~Socket() {
        std::lock_guard guard(g_client_lock);
        g_clients.erase(s);
        closesocket(s);
    }

    bool fill() {
        char chunk[16384];
        int n = recv(s, chunk, sizeof(chunk), 0);
        if (n > 0)
            buffer.append(chunk, n);
        return n > 0;
    }
    bool take(usize size, std::string& out) {
        while (buffer.size() < size)
            if (!fill())
                return false;
        out = buffer.substr(0, size);
        buffer.erase(0, size);
        return true;
    }
    bool write(const std::string& data) {
        for (usize done = 0; done < data.size();) {
            int n = send(s, data.data() + done, (int)(data.size() - done), 0);
            if (n <= 0)
                return false;
            done += n;
        }
        return true;
    }
};

// Value of a header in "...\r\nName: value\r\n..." text; empty if absent.
std::string header(const std::string& head, const char* name) {
    usize length = strlen(name);
    for (usize at = head.find("\r\n"); at != head.npos; at = head.find("\r\n", at)) {
        at += 2;
        if (_strnicmp(head.c_str() + at, name, length) || head[at + length] != ':')
            continue;
        usize from = head.find_first_not_of(" \t", at + length + 1);
        return head.substr(from, head.find("\r\n", from) - from);
    }
    return {};
}

std::string accept_key(std::string key) {
    key += "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"; // RFC 6455
    BYTE digest[20];
    BCryptHash(BCRYPT_SHA1_ALG_HANDLE, nullptr, 0, (PUCHAR)key.data(), (ULONG)key.size(), digest,
               sizeof(digest));
    char text[32];
    DWORD size = sizeof(text);
    CryptBinaryToStringA(digest, sizeof(digest), CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF, text, &size);
    return text;
}

bool send_frame(Socket& socket, u8 opcode, const std::string& payload) {
    std::string frame(1, (char)(0x80 | opcode));
    if (payload.size() < 126) {
        frame += (char)payload.size();
    } else if (payload.size() < 65536) {
        frame += (char)126;
        frame += (char)(payload.size() >> 8);
        frame += (char)payload.size();
    } else {
        return false; // no answer is this long
    }
    return socket.write(frame + payload);
}

void serve_activity(Socket& socket) {
    constexpr u8 CONTINUATION = 0, TEXT_FRAME = 1, CLOSE = 8, PING = 9, PONG = 10;
    std::string message, part, mask;
    while (g_account.local_live_signed_in() && socket.take(2, part)) {
        u8 opcode = part[0] & 15;
        bool final = part[0] & 0x80;
        u64 size = part[1] & 127;
        if (!(part[1] & 0x80))
            return; // clients always mask
        if (size > 125) {
            if (!socket.take(size == 126 ? 2 : 8, part))
                return;
            size = 0;
            for (char byte : part)
                size = size << 8 | (u8)byte;
        }
        if (size > k_max_request - message.size() || !socket.take(4, mask) || !socket.take((usize)size, part))
            return;
        for (usize i = 0; i < part.size(); ++i)
            part[i] ^= mask[i & 3];
        if (opcode == CLOSE) {
            send_frame(socket, CLOSE, part);
            return;
        }
        if (opcode == PING && !send_frame(socket, PONG, part))
            return;
        if (opcode != TEXT_FRAME && opcode != CONTINUATION)
            continue;
        message += part;
        if (!final)
            continue;
        std::string reply = live_activity_message(message);
        message.clear();
        if (!reply.empty() && !send_frame(socket, TEXT_FRAME, reply))
            return;
    }
}

DWORD WINAPI serve(void* context) {
    Socket socket = {(SOCKET)context};
    const std::string prefix = "/" + g_key + "/";
    while (g_account.local_live_signed_in()) {
        usize end;
        while ((end = socket.buffer.find("\r\n\r\n")) == std::string::npos)
            if (socket.buffer.size() > 65536 || !socket.fill())
                return 0;
        std::string head;
        LiveRequest request;
        LiveResponse response;
        socket.take(end + 4, head);
        usize verb = head.find(' '), target = head.find(' ', verb + 1);
        if (verb == head.npos || target == head.npos || head.compare(verb + 1, prefix.size(), prefix))
            return 0;
        request.method = head.substr(0, verb);
        std::string& url = request.url;
        url = "https://" + head.substr(verb + 1 + prefix.size(), target - verb - 1 - prefix.size());
        std::string_view rest(url.data() + sizeof("https://") - 1, url.size() - (sizeof("https://") - 1));
        std::string host = service_host(rest.substr(0, rest.find('/')));
        if (host.empty() || !g_account.local_live_signed_in())
            return 0;
        if (std::string key = header(head, "Sec-WebSocket-Key"); !key.empty()) {
            if (!url.starts_with("https://rta.xboxlive.com/")) {
                LOG_W("live", "no local WebSocket service at %s", host.c_str());
                return 0;
            }
            std::string protocol = header(head, "Sec-WebSocket-Protocol");
            if (socket.write(
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                    "Sec-WebSocket-Accept: " +
                    accept_key(key) + "\r\n" +
                    (protocol.empty() ? "" : "Sec-WebSocket-Protocol: " + protocol + "\r\n") + "\r\n")) {
                LOG_I("live", "real-time activity connected");
                serve_activity(socket);
            }
            return 0;
        }
        u32 status = 411; // Length Required
        u64 size = strtoull(header(head, "Content-Length").c_str(), nullptr, 10);
        bool readable = header(head, "Transfer-Encoding").empty() && size <= k_max_request;
        if (readable) {
            if (!socket.take((usize)size, request.body))
                return 0;
            request.if_match = header(head, "If-Match");
            request.if_none_match = header(head, "If-None-Match");
            request.range = header(head, "Range");
            status = live_request(request, response);
        }
        // Paths as well as queries can contain identifiers and private blob names. Keep the
        // origin and status, never request/response bodies or real-time activity payloads.
        log_printf(status < 400 ? LOG_LEVEL_INFO : LOG_LEVEL_WARN, "live", "%s: %u", host.c_str(), status);
        if (!socket.write("HTTP/1.1 " + std::to_string(status) + " \r\nContent-Type: " + response.type +
                          "\r\n" + response.headers +
                          "Content-Length: " + std::to_string(response.body.size()) + "\r\n\r\n" +
                          (request.method == "HEAD" ? "" : response.body)) ||
            !readable)
            return 0;
    }
    return 0;
}

DWORD WINAPI accept_loop(void*) {
    for (;;) {
        SOCKET s = accept(g_listener, nullptr, nullptr);
        if (s == INVALID_SOCKET)
            return 0;
        {
            std::lock_guard guard(g_client_lock);
            if (!g_account.local_live_signed_in() || g_clients.size() == 128) {
                closesocket(s);
                continue;
            }
            g_clients.insert(s);
        }
        HANDLE thread = CreateThread(nullptr, 0, serve, (void*)s, 0, nullptr);
        if (thread)
            CloseHandle(thread);
        else {
            Socket rejected = {s};
        }
    }
}

BOOL CALLBACK start(INIT_ONCE*, void*, void**) {
    WSADATA data;
    u64 key[2];
    sockaddr_in address = {AF_INET};
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int size = sizeof(address);
    HANDLE thread = nullptr;
    bool winsock = WSAStartup(MAKEWORD(2, 2), &data) == 0;
    if (winsock && !BCryptGenRandom(nullptr, (PUCHAR)key, sizeof(key), BCRYPT_USE_SYSTEM_PREFERRED_RNG)) {
        g_listener = socket(AF_INET, SOCK_STREAM, 0);
        if (g_listener != INVALID_SOCKET && !bind(g_listener, (sockaddr*)&address, sizeof(address)) &&
            !listen(g_listener, SOMAXCONN) && !getsockname(g_listener, (sockaddr*)&address, &size)) {
            char text[33];
            snprintf(text, sizeof(text), "%016llx%016llx", key[0], key[1]);
            g_key = text;
            g_port = ntohs(address.sin_port);
            thread = CreateThread(nullptr, 0, accept_loop, nullptr, 0, nullptr);
        }
    }
    if (!thread) {
        LOG_E("live", "the local Xbox Live service could not start (%d)", WSAGetLastError());
        if (g_listener != INVALID_SOCKET)
            closesocket(g_listener);
        g_listener = INVALID_SOCKET;
        g_port = 0;
        if (winsock)
            WSACleanup();
        return TRUE;
    }
    CloseHandle(thread);
    LOG_I("live", "local Xbox Live service on port %u", g_port);
    return TRUE;
}

// Mode and host classification are distinct from listener readiness. A failed initialization, or
// a signed-out/Microsoft-only profile, must never turn a local service URL into a real connection.
bool live_ready() {
    return g_account.local_live_signed_in() &&
           InitOnceExecuteOnce(&g_start, start, nullptr, nullptr) && g_port &&
           g_account.local_live_signed_in();
}

constexpr DWORD k_modern_tls = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;

bool set_direct(HINTERNET request) {
    WINHTTP_PROXY_INFO direct = {WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS};
    DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    return WinHttpSetOption(request, WINHTTP_OPTION_PROXY, &direct, sizeof(direct)) &&
           WinHttpSetOption(request, WINHTTP_OPTION_REDIRECT_POLICY, &redirects, sizeof(redirects));
}

// WinHTTP's secure-defaults flag forbids loopback HTTP. Keep the original policy in the handle
// registry and restore its external constraints: secure requests, modern-only TLS, no TLS fallback,
// and no HTTPS -> HTTP redirects. Native GDK sessions are forwarded unchanged.
HINTERNET WINAPI hk_WinHttpOpen(LPCWSTR agent, DWORD access, LPCWSTR proxy, LPCWSTR bypass, DWORD flags) {
    bool secure =
        g_account.local_live() && (flags & WINHTTP_FLAG_SECURE_DEFAULTS) == WINHTTP_FLAG_SECURE_DEFAULTS;
    if (secure)
        flags = (flags & ~WINHTTP_FLAG_SECURE_DEFAULTS) | WINHTTP_FLAG_ASYNC;
    HINTERNET session = WinHttpOpen(agent, access, proxy, bypass, flags);
    DWORD error = GetLastError();
    if (session && secure) {
        DWORD modern = k_modern_tls;
        DWORD tls12 = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2; // before Windows 11 there is no 1.3
        DWORD fallback = FALSE;
        DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
        if ((!WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &modern, sizeof(modern)) &&
             !WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &tls12, sizeof(tls12))) ||
            !WinHttpSetOption(session, WINHTTP_OPTION_TLS_PROTOCOL_INSECURE_FALLBACK, &fallback, sizeof(fallback)) ||
            !WinHttpSetOption(session, WINHTTP_OPTION_REDIRECT_POLICY, &redirects, sizeof(redirects))) {
            error = GetLastError();
            WinHttpCloseHandle(session);
            session = nullptr;
        }
    }
    remember_handle(session, {HttpKind::Session, secure});
    SetLastError(error);
    return session;
}

HINTERNET WINAPI hk_WinHttpConnect(HINTERNET session, LPCWSTR host, INTERNET_PORT port, DWORD reserved) {
    std::string raw = narrow(host);
    std::string service = service_host(raw);
    bool local = !g_account.native_session() && targets_service_host(raw);
    if (local && (service.empty() || !live_ready())) {
        SetLastError(ERROR_WINHTTP_CANNOT_CONNECT);
        return nullptr;
    }
    HINTERNET connection = local ? WinHttpConnect(session, L"127.0.0.1", g_port, reserved)
                                 : WinHttpConnect(session, host, port, reserved);
    DWORD error = GetLastError();
    remember_handle(connection, {HttpKind::Connection, http_handle(session).secure, local,
                                 std::wstring(service.begin(), service.end())});
    SetLastError(error);
    return connection;
}

HINTERNET WINAPI hk_WinHttpOpenRequest(HINTERNET connection, LPCWSTR verb, LPCWSTR object, LPCWSTR version,
                                       LPCWSTR referrer, LPCWSTR* types, DWORD flags) {
    HttpHandle info = http_handle(connection);
    if (info.local && !g_account.local_live_signed_in()) {
        SetLastError(ERROR_ACCESS_DENIED);
        return nullptr;
    }
    if (!info.local && info.secure && !(flags & WINHTTP_FLAG_SECURE)) {
        SetLastError(ERROR_ACCESS_DENIED);
        return nullptr;
    }
    std::wstring path;
    if (info.local) {
        path = L"/" + std::wstring(g_key.begin(), g_key.end()) + L"/" + info.host;
        if (!object || *object != L'/')
            path += L'/';
        path += object ? object : L"";
        object = path.c_str();
        flags &= ~WINHTTP_FLAG_SECURE;
    }
    HINTERNET request = WinHttpOpenRequest(connection, verb, object, version, referrer, types, flags);
    DWORD error = GetLastError();
    if (request && info.local && !set_direct(request)) {
        error = GetLastError();
        WinHttpCloseHandle(request);
        request = nullptr;
    }
    remember_handle(request, {HttpKind::Request, info.secure, info.local});
    SetLastError(error);
    return request;
}

BOOL WINAPI hk_WinHttpSetOption(HINTERNET handle, DWORD option, LPVOID value, DWORD size) {
    HttpHandle info = http_handle(handle);
    if (info.local && info.kind == HttpKind::Request) {
        // SDK proxy configuration sometimes runs after OpenRequest. Never give a caller-supplied
        // proxy or redirect policy the loopback route key or title request body.
        if (option == WINHTTP_OPTION_PROXY || option == WINHTTP_OPTION_REDIRECT_POLICY)
            return set_direct(handle);
#ifdef WINHTTP_OPTION_RESOLUTION_HOSTNAME
        if (option == WINHTTP_OPTION_RESOLUTION_HOSTNAME) {
            SetLastError(ERROR_ACCESS_DENIED);
            return FALSE;
        }
#endif
#ifdef WINHTTP_OPTION_PROXY_RESULT_ENTRY
        if (option == WINHTTP_OPTION_PROXY_RESULT_ENTRY) {
            SetLastError(ERROR_ACCESS_DENIED);
            return FALSE;
        }
#endif
    }
    if (info.secure && value && size >= sizeof(DWORD)) {
        DWORD setting;
        memcpy(&setting, value, sizeof(setting));
        if ((option == WINHTTP_OPTION_SECURE_PROTOCOLS && (!setting || (setting & ~k_modern_tls))) ||
            (option == WINHTTP_OPTION_TLS_PROTOCOL_INSECURE_FALLBACK && setting) ||
            (option == WINHTTP_OPTION_REDIRECT_POLICY && setting == WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS)) {
            SetLastError(ERROR_ACCESS_DENIED);
            return FALSE;
        }
    }
    return WinHttpSetOption(handle, option, value, size);
}

BOOL WINAPI hk_WinHttpSendRequest(HINTERNET request, LPCWSTR headers, DWORD headers_length, LPVOID data,
                                  DWORD data_length, DWORD total_length, DWORD_PTR context) {
    if (http_handle(request).local) {
        if (!g_account.local_live_signed_in()) {
            SetLastError(ERROR_ACCESS_DENIED);
            return FALSE;
        }
        if (!set_direct(request)) // pin direct transport again after any changes to the parent session
            return FALSE;
    }
    return WinHttpSendRequest(request, headers, headers_length, data, data_length, total_length, context);
}

BOOL WINAPI hk_WinHttpCloseHandle(HINTERNET handle) {
    // Drop before calling WinHTTP, which may run a callback that opens or closes another handle.
    remember_handle(handle, {});
    return WinHttpCloseHandle(handle);
}
} // namespace

bool live_url(const char* text) {
    if (!text)
        return false;
    std::string_view url = text;
    for (std::string_view scheme : {"https://", "wss://"}) {
        if (url.size() >= scheme.size() && !_strnicmp(url.data(), scheme.data(), scheme.size())) {
            url.remove_prefix(scheme.size());
            std::string_view authority = url.substr(0, url.find_first_of("/?#"));
            if (authority.find('@') != authority.npos)
                return false;
            return !service_host(authority.substr(0, authority.find(':'))).empty() && live_ready();
        }
    }
    return false;
}

bool live_url(const wchar_t* text) {
    return live_url(narrow(text).c_str());
}

bool live_is_local_request(void* request) {
    HttpHandle info = http_handle(request);
    return info.kind == HttpKind::Request && info.local && g_account.local_live_signed_in();
}

void live_sign_out() {
    std::lock_guard guard(g_client_lock);
    // shutdown wakes a thread blocked in recv (including an idle activity WebSocket). Socket's
    // owner does the close, under the same lock, so no recycled descriptor is ever shut down.
    for (SOCKET s : g_clients)
        shutdown(s, SD_BOTH);
}

const HleExport g_live_overrides[] = {
    HLE_EXPORT_AS(hk_WinHttpConnect, "WinHttpConnect"),
    HLE_EXPORT_AS(hk_WinHttpOpenRequest, "WinHttpOpenRequest"),
    HLE_EXPORT_AS(hk_WinHttpOpen, "WinHttpOpen"),
    HLE_EXPORT_AS(hk_WinHttpSetOption, "WinHttpSetOption"),
    HLE_EXPORT_AS(hk_WinHttpSendRequest, "WinHttpSendRequest"),
    HLE_EXPORT_AS(hk_WinHttpCloseHandle, "WinHttpCloseHandle"),
};
const u32 g_live_override_count = ARRAY_COUNT(g_live_overrides);
