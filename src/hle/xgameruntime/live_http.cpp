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

#include "common/log.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/user.h"

namespace {
constexpr usize k_max_request = 16 * 1024 * 1024;

INIT_ONCE g_start = INIT_ONCE_STATIC_INIT;
SOCKET g_listener = INVALID_SOCKET;
INTERNET_PORT g_port;
// Leads every path, so other programs on this PC can't use the service.
std::string g_key;
std::string g_origin; // "http://127.0.0.1:<port>/<key>/", empty unless the service runs

std::mutex g_lock;
std::unordered_map<HINTERNET, std::wstring> g_connections; // WinHTTP connection -> the host asked for

std::string narrow(const wchar_t* text) {
    std::string out;
    for (; text && *text; ++text)
        out += *text < 128 ? (char)*text : '?';
    return out;
}

struct Socket {
    SOCKET s;
    std::string buffer; // received, not consumed yet
    ~Socket() { closesocket(s); }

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
    while (socket.take(2, part)) {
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
        LOG_D("live", "activity %s -> %s", message.c_str(), reply.c_str());
        message.clear();
        if (!reply.empty() && !send_frame(socket, TEXT_FRAME, reply))
            return;
    }
}

DWORD WINAPI serve(void* context) {
    Socket socket = {(SOCKET)context};
    const std::string prefix = "/" + g_key + "/";
    for (;;) {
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
        if (std::string key = header(head, "Sec-WebSocket-Key"); !key.empty()) {
            if (!url.starts_with("https://rta.xboxlive.com/")) {
                LOG_W("live", "no local WebSocket service at %s", url.c_str());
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
        // Queries can hold what the player typed; the path names the service well enough.
        log_printf(status < 400 ? LOG_LEVEL_INFO : LOG_LEVEL_WARN, "live", "%s %s: %u",
                   request.method.c_str(), url.substr(0, url.find('?')).c_str(), status);
        if (!socket.write("HTTP/1.1 " + std::to_string(status) + " \r\nContent-Type: " + response.type +
                          "\r\n" + response.headers +
                          "Content-Length: " + std::to_string(response.body.size()) + "\r\n\r\n" +
                          (request.method == "HEAD" ? "" : response.body)) ||
            !readable)
            return 0;
    }
}

DWORD WINAPI accept_loop(void*) {
    for (;;) {
        SOCKET s = accept(g_listener, nullptr, nullptr);
        if (s == INVALID_SOCKET)
            return 0;
        HANDLE thread = CreateThread(nullptr, 0, serve, (void*)s, 0, nullptr);
        if (thread)
            CloseHandle(thread);
        else
            closesocket(s);
    }
}

BOOL CALLBACK start(INIT_ONCE*, void*, void**) {
    WSADATA data;
    u64 key[2];
    sockaddr_in address = {AF_INET};
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int size = sizeof(address);
    HANDLE thread = nullptr;
    if (!WSAStartup(MAKEWORD(2, 2), &data) &&
        !BCryptGenRandom(nullptr, (PUCHAR)key, sizeof(key), BCRYPT_USE_SYSTEM_PREFERRED_RNG)) {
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
        return TRUE;
    }
    CloseHandle(thread);
    g_origin = "http://127.0.0.1:" + std::to_string(g_port) + "/" + g_key + "/";
    LOG_I("live", "local Xbox Live service on port %u", g_port);
    return TRUE;
}

// A native sign-in talks to the real services.
bool live_host(std::string_view host) {
    if (!g_account.local_live())
        return false;
    for (std::string_view domain : {".xboxlive.com", ".playfabapi.com"})
        if (host.size() > domain.size() &&
            !_strnicmp(host.data() + host.size() - domain.size(), domain.data(), domain.size()))
            return InitOnceExecuteOnce(&g_start, start, nullptr, nullptr) && !g_origin.empty();
    return false;
}

// Sessions with secure defaults refuse plain HTTP, which is what carries requests to the service. Such a
// session keeps the rest of what the flag asks for: asynchronous calls and no TLS version before 1.2.
HINTERNET WINAPI hk_WinHttpOpen(LPCWSTR agent, DWORD access, LPCWSTR proxy, LPCWSTR bypass, DWORD flags) {
    bool secure =
        g_account.local_live() && (flags & WINHTTP_FLAG_SECURE_DEFAULTS) == WINHTTP_FLAG_SECURE_DEFAULTS;
    if (secure)
        flags = (flags & ~WINHTTP_FLAG_SECURE_DEFAULTS) | WINHTTP_FLAG_ASYNC;
    HINTERNET session = WinHttpOpen(agent, access, proxy, bypass, flags);
    DWORD error = GetLastError();
    if (session && secure) {
        DWORD modern = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
        DWORD tls12 = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2; // before Windows 11 there is no 1.3
        if (!WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &modern, sizeof(modern)) &&
            !WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &tls12, sizeof(tls12))) {
            error = GetLastError();
            WinHttpCloseHandle(session);
            session = nullptr;
        }
    }
    SetLastError(error);
    return session;
}

HINTERNET WINAPI hk_WinHttpConnect(HINTERNET session, LPCWSTR host, INTERNET_PORT port, DWORD reserved) {
    bool local = live_host(narrow(host));
    HINTERNET connection = local ? WinHttpConnect(session, L"127.0.0.1", g_port, reserved)
                                 : WinHttpConnect(session, host, port, reserved);
    DWORD error = GetLastError();
    if (connection) {
        // WinHTTP reuses handle values, so each new connection replaces what its handle meant before.
        std::lock_guard guard(g_lock);
        if (local)
            g_connections[connection] = host;
        else
            g_connections.erase(connection);
    }
    SetLastError(error);
    return connection;
}

HINTERNET WINAPI hk_WinHttpOpenRequest(HINTERNET connection, LPCWSTR verb, LPCWSTR object, LPCWSTR version,
                                       LPCWSTR referrer, LPCWSTR* types, DWORD flags) {
    std::wstring path;
    {
        std::lock_guard guard(g_lock);
        if (auto it = g_connections.find(connection); it != g_connections.end())
            path = L"/" + std::wstring(g_key.begin(), g_key.end()) + L"/" + it->second;
    }
    if (path.empty())
        return WinHttpOpenRequest(connection, verb, object, version, referrer, types, flags);
    if (!object || *object != L'/')
        path += L'/';
    path += object ? object : L"";
    return WinHttpOpenRequest(connection, verb, path.c_str(), version, referrer, types,
                              flags & ~WINHTTP_FLAG_SECURE);
}
} // namespace

bool live_url(const char* text) {
    std::string_view url = text;
    for (std::string_view scheme : {"https://", "wss://"}) {
        if (url.starts_with(scheme)) {
            url.remove_prefix(scheme.size());
            return live_host(url.substr(0, url.find_first_of(":/?#")));
        }
    }
    return false;
}

bool live_url(const wchar_t* text) {
    return live_url(narrow(text).c_str());
}

bool live_is_local_request(void* request) {
    if (g_origin.empty())
        return false;
    DWORD size = 0;
    WinHttpQueryOption(request, WINHTTP_OPTION_URL, nullptr, &size);
    std::wstring url(size / sizeof(wchar_t), L'\0');
    return size && WinHttpQueryOption(request, WINHTTP_OPTION_URL, url.data(), &size) &&
           url.starts_with(std::wstring(g_origin.begin(), g_origin.end()));
}

const HleExport g_live_overrides[] = {
    HLE_EXPORT_AS(hk_WinHttpConnect, "WinHttpConnect"),
    HLE_EXPORT_AS(hk_WinHttpOpenRequest, "WinHttpOpenRequest"),
    HLE_EXPORT_AS(hk_WinHttpOpen, "WinHttpOpen"),
};
const u32 g_live_override_count = ARRAY_COUNT(g_live_overrides);
