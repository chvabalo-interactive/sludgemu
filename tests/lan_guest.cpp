// Integration guest: run this PE through two independent emulators. No broker, Internet
// access or fixed peer address. Discovery multicast stays on the loopback interface.
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

namespace {
struct Packet {
    enum Kind { Discover = 1, Offer, Join, Accepted, Move, State } kind;
    DWORD session, value;
};

static sockaddr_in endpoint(ULONG address, USHORT port) {
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(address);
    addr.sin_port = htons(port);
    return addr;
}

static SOCKET open_udp(sockaddr_in addr) {
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    DWORD deadline = 10000;
    if (s == INVALID_SOCKET || setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (char*)&deadline, sizeof(deadline)) ||
        bind(s, (sockaddr*)&addr, sizeof(addr)))
        ExitProcess(10);
    return s;
}

static void send_packet(SOCKET s, const sockaddr_in& to, Packet packet) {
    if (sendto(s, (char*)&packet, sizeof(packet), 0, (const sockaddr*)&to, sizeof(to)) != sizeof(packet))
        ExitProcess(11);
}

static Packet receive(SOCKET s, Packet::Kind kind, sockaddr_in& from, DWORD expected) {
    Packet packet;
    int size = sizeof(from);
    if (recvfrom(s, (char*)&packet, sizeof(packet), 0, (sockaddr*)&from, &size) != sizeof(packet) ||
        packet.kind != kind || (expected && packet.session != expected))
        ExitProcess(20 + kind);
    return packet;
}

static USHORT preferred_port() {
    using Query = HRESULT(WINAPI*)(const GUID*, const GUID*, void***);
    using GetPort = HRESULT(WINAPI*)(void**, USHORT*);
    auto module = LoadLibraryW(L"xgameruntime.dll");
    auto query = module ? (Query)GetProcAddress(module, "QueryApiImpl") : nullptr;
    const GUID network = {0x37e56907, 0x2f10, 0x41e8, {0xb7,0x2f,0x36,0xed,0xb1,0x85,0x33,0x1a}};
    void** object = nullptr;
    USHORT port = 0;
    if (!query || FAILED(query(&network, &network, &object)) ||
        FAILED(((GetPort)(*(void***)object)[3])(object, &port)) || !port)
        ExitProcess(12);
    return port;
}
} // namespace

extern "C" void lan_main() {
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data))
        ExitProcess(13);
    SOCKET game = open_udp(endpoint(INADDR_LOOPBACK, preferred_port()));
    const auto discovery = endpoint(0xefff3751, 49371);
    sockaddr_in remote = {};
    if (GetEnvironmentVariableW(L"SLUDGE_TEST_HOST", nullptr, 0)) {
        SOCKET lobby = open_udp(endpoint(INADDR_ANY, 49371));
        ip_mreq membership = {discovery.sin_addr, endpoint(INADDR_LOOPBACK, 0).sin_addr};
        if (setsockopt(lobby, IPPROTO_IP, IP_ADD_MEMBERSHIP, (char*)&membership, sizeof(membership)))
            ExitProcess(14);
        HANDLE ready = CreateEventW(nullptr, TRUE, TRUE, L"Local\\sludgemuLanFixtureReady");
        if (!ready)
            ExitProcess(15);
        DWORD session = GetCurrentProcessId();
        auto discover = receive(lobby, Packet::Discover, remote, 0);
        send_packet(game, remote, {Packet::Offer, session, discover.value});
        auto join = receive(game, Packet::Join, remote, session);
        if (join.value != discover.value || join.value == session)
            ExitProcess(16);
        send_packet(game, remote, {Packet::Accepted, session, 1});
        auto move = receive(game, Packet::Move, remote, session);
        send_packet(game, remote, {Packet::State, session, 1 + move.value});
        CloseHandle(ready);
        closesocket(lobby);
    } else {
        auto local = endpoint(INADDR_LOOPBACK, 0).sin_addr;
        DWORD ttl = 0;
        if (setsockopt(game, IPPROTO_IP, IP_MULTICAST_IF, (char*)&local, sizeof(local)) ||
            setsockopt(game, IPPROTO_IP, IP_MULTICAST_TTL, (char*)&ttl, sizeof(ttl)))
            ExitProcess(17);
        DWORD self = GetCurrentProcessId();
        send_packet(game, discovery, {Packet::Discover, 0, self});
        auto offer = receive(game, Packet::Offer, remote, 0);
        if (!offer.session || offer.session == self || offer.value != self)
            ExitProcess(18);
        send_packet(game, remote, {Packet::Join, offer.session, self});
        auto start = receive(game, Packet::Accepted, remote, offer.session);
        send_packet(game, remote, {Packet::Move, offer.session, self});
        auto state = receive(game, Packet::State, remote, offer.session);
        if (start.value != 1 || state.value != start.value + self)
            ExitProcess(19);
    }
    closesocket(game);
    WSACleanup();
    ExitProcess(0);
}
