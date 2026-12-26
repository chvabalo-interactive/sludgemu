using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

static void Check(bool success, string scenario)
{
    if (!success) throw new InvalidOperationException(scenario);
}

Check(OAuth.Challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk") ==
      "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM", "RFC 7636 Appendix B");
foreach (string target in new[] { "/?code=x", "/?code=x&state=no", "/x?state=yes&code=x",
    "/?state=yes&code=x&%63ode=y", "/?code=x&state=yes&state=yes", "/?state=yes&code=x&error=no" })
    Check(OAuth.ParseCallback(target, "yes") == null, "callback ambiguity or request forgery");
Check(OAuth.ParseCallback("/?error=access_denied&state=yes", "yes") == "", "consent denial");
using (var listener = new TcpListener(IPAddress.Loopback, 0)) {
    listener.Start();
    using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
    string host = $"localhost:{((IPEndPoint)listener.LocalEndpoint).Port}";
    var result = OAuth.Listen(listener, host, "nonce", deadline.Token);
    using var browser = new HttpClient(new HttpClientHandler { UseProxy = false });
    foreach (var (header, state, expected) in new[] { ("bad.invalid", "nonce", 400), (host, "wrong", 400), (host, "nonce", 200) }) {
        // Connect to the listener's actual IPv4 endpoint, not a possibly IPv6-first
        // localhost lookup. The HTTP Host header under test remains independent.
        using var request = new HttpRequestMessage(HttpMethod.Get, $"http://{listener.LocalEndpoint}/?code=a%2Bb%3D&state={state}");
        request.Headers.Host = header;
        using var response = await browser.SendAsync(request, deadline.Token);
        Check((int)response.StatusCode == expected && response.Headers.CacheControl?.NoStore == true, "loopback headers");
        Check(!(await response.Content.ReadAsStringAsync()).Contains("a+b"), "callback must not echo the code");
    }
    Check(await result == "a+b=", "encoded code round trip");
}
var root = Directory.CreateTempSubdirectory();
try {
    string file = Path.Combine(root.FullName, "session");
    var first = new Session("account-one", Convert.ToHexString(RandomNumberGenerator.GetBytes(32)), null);
    Check(Vault.Read(file) == null, "offline start");
    Vault.Save(file, first);
    Check(Vault.Read(file) == first && File.ReadAllBytes(file).AsSpan().IndexOf(Encoding.UTF8.GetBytes(first.Refresh)) < 0, "DPAPI round trip");
    var second = new Session("account-two", "rotated", "other grant");
    var selected = first with { Generation = Guid.NewGuid() };
    var local = Broker.Snapshot(selected, null, null);
    Check(local.Length == 76 && BitConverter.ToUInt64(local, 36) == 0, "Microsoft is not Xbox");
    Check(!local.AsSpan(44).SequenceEqual(Broker.Snapshot(second, null, null).AsSpan(44)), "save isolation");
    Check(local.SequenceEqual(Broker.Snapshot(selected with { Refresh = "renewed" }, null, null)), "refresh keeps save owner");
    using var signal = new EventWaitHandle(false, EventResetMode.ManualReset, $@"Local\SludgeMu.SignOut.{selected.Generation:N}");
    selected.NotifySignOut();
    Check(signal.WaitOne(0), "running guest receives sign-out");
    Vault.Save(file, second);
    Check(Vault.Read(file) == second, "replace account");
    var corrupt = File.ReadAllBytes(file);
    corrupt[^1] ^= 1;
    File.WriteAllBytes(file, corrupt);
    try { Vault.Read(file); throw new InvalidOperationException("accepted damaged cache"); }
    catch (CryptographicException) { }
    Vault.Forget(file);
    Check(Vault.Read(file) == null, "forget corrupt session");
} finally { root.Delete(true); }
using var doc = JsonDocument.Parse("""{"profileUsers":[{"id":"1234","settings":[{"id":"Gamertag","value":"Test"},{"id":"GameDisplayPicRaw","value":"https://xboxlive.com.example.org/image"}]}]}""");
var profile = Broker.ParseProfile(doc.RootElement);
Check(profile.Xuid == 1234 && profile.Tag == "Test" && profile.Picture == null, "untrusted gamerpic origin");
using var empty = JsonDocument.Parse("""{"profileUsers":[]}""");
try { Broker.ParseProfile(empty.RootElement); throw new InvalidOperationException("accepted empty Xbox profile"); }
catch (AccountError) { }
Console.WriteLine("Passed: PKCE, loopback callback, denial, state, DPAPI, profile validation and sign-out.");
