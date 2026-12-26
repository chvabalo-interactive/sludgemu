using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

// Only fixed, locally authored messages may cross the broker boundary.
internal sealed class AccountError(string message) : Exception(message);

internal static class OAuth
{
    const string ClientId = "fbfbed6e-556e-452a-ac0f-f011a0d81010";
    const string Authority = "https://login.microsoftonline.com/consumers/oauth2/v2.0/";
    internal const string Microsoft = "https://graph.microsoft.com/User.Read offline_access";
    internal const string Xbox = "XboxLive.signin XboxLive.offline_access";
    internal static readonly HttpClient Http = new(new HttpClientHandler {
        AllowAutoRedirect = false, UseCookies = false
    }) { Timeout = TimeSpan.FromSeconds(25), MaxResponseContentBufferSize = 1024 * 1024 };

    static string Base64Url(byte[] bytes) => Convert.ToBase64String(bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_');
    internal static string Challenge(string verifier) => Base64Url(SHA256.HashData(Encoding.ASCII.GetBytes(verifier)));

    // Only the expected state can finish a login (including an explicit denial). Ignore
    // unrelated browser requests and localhost probes instead of burning the pending state.
    internal static string? ParseCallback(string target, string state)
    {
        if (!target.StartsWith("/?", StringComparison.Ordinal) || target.Contains('#')) return null;
        var fields = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var field in target[2..].Split('&')) {
            int sep = field.IndexOf('=');
            if (sep < 1 || !fields.TryAdd(WebUtility.UrlDecode(field[..sep]), WebUtility.UrlDecode(field[(sep + 1)..])))
                return null;
        }
        if (fields.GetValueOrDefault("state") != state) return null;
        if (fields.ContainsKey("error")) return fields.ContainsKey("code") ? null : "";
        return fields.TryGetValue("code", out var code) && !string.IsNullOrWhiteSpace(code) ? code : null;
    }

    static async Task<string?> Receive(TcpClient client, string host, string state, CancellationToken cancel)
    {
        var stream = client.GetStream();
        var bytes = new byte[16384];
        int count = 0;
        while (true) {
            int read = await stream.ReadAsync(bytes.AsMemory(count), cancel);
            if (read == 0) return null;
            count += read;
            if (bytes.AsSpan(0, count).IndexOf("\r\n\r\n"u8) >= 0) break;
            if (count == bytes.Length) return null;
        }
        string[] lines = Encoding.ASCII.GetString(bytes, 0, count).Split("\r\n");
        var first = lines[0].Split(' ');
        var hosts = lines.TakeWhile(line => line.Length != 0).Where(line => line.StartsWith("Host:", StringComparison.OrdinalIgnoreCase)).ToArray();
        string? code = first is ["GET", _, "HTTP/1.1"] && hosts.Length == 1 && hosts[0][5..].Trim() == host
            ? ParseCallback(first[1], state) : null;
        string status = code == null ? "400 Bad Request" : "200 OK";
        string text = code == null ? "Invalid request." : "Return to sludgemu to check the sign-in result. You can close this tab.";
        var reply = Encoding.ASCII.GetBytes($"HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'none'\r\nConnection: close\r\n\r\n{text}");
        try { await stream.WriteAsync(reply, cancel); } catch (IOException) { /* Browser closed after redirect. */ }
        return code;
    }

    internal static async Task<string> Listen(TcpListener listener, string host, string state, CancellationToken cancel)
    {
        while (true) {
            using var client = await listener.AcceptTcpClientAsync(cancel);
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            deadline.CancelAfter(TimeSpan.FromSeconds(3));
            try {
                string? code = await Receive(client, host, state, deadline.Token);
                if (code != null) return code;
            } catch (OperationCanceledException) when (!cancel.IsCancellationRequested) { }
              catch (IOException) { /* Incomplete connection; still waiting for the browser. */ }
        }
    }

    internal static async Task<JsonElement> SignIn(string scope, CancellationToken cancel)
    {
        string verifier = Base64Url(RandomNumberGenerator.GetBytes(32));
        string state = Base64Url(RandomNumberGenerator.GetBytes(32));
        using var listener = new TcpListener(IPAddress.Loopback, 0) { ExclusiveAddressUse = true };
        listener.Start();
        string host = $"localhost:{((IPEndPoint)listener.LocalEndpoint).Port}";
        string redirect = $"http://{host}/";
        var query = new FormUrlEncodedContent(new Dictionary<string, string> {
            ["client_id"] = ClientId, ["response_type"] = "code", ["response_mode"] = "query",
            ["scope"] = scope, ["redirect_uri"] = redirect, ["prompt"] = "select_account",
            ["state"] = state, ["code_challenge"] = Challenge(verifier), ["code_challenge_method"] = "S256"
        });
        cancel.ThrowIfCancellationRequested();
        using var browser = Process.Start(new ProcessStartInfo(Authority + "authorize?" + await query.ReadAsStringAsync()) {
            UseShellExecute = true
        });
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        timeout.CancelAfter(TimeSpan.FromMinutes(5));
        string code = await Listen(listener, host, state, timeout.Token);
        listener.Stop();
        if (code.Length == 0) throw new AccountError("Authorization declined or unavailable. Check application permissions.");
        return await Exchange(scope, new() { ["grant_type"] = "authorization_code", ["code"] = code,
            ["redirect_uri"] = redirect, ["code_verifier"] = verifier }, cancel);
    }

    internal static Task<JsonElement> Refresh(string refresh, string scope) =>
        Exchange(scope, new() { ["grant_type"] = "refresh_token", ["refresh_token"] = refresh });

    static async Task<JsonElement> Exchange(string scope, Dictionary<string, string> fields, CancellationToken cancel = default)
    {
        fields["client_id"] = ClientId;
        fields["scope"] = scope;
        using var response = await Http.PostAsync(Authority + "token", new FormUrlEncodedContent(fields), cancel);
        var result = await response.Content.ReadFromJsonAsync<JsonElement>();
        if (!response.IsSuccessStatusCode) {
            string? error = result.TryGetProperty("error", out var kind) ? kind.GetString() : null;
            throw new AccountError(error switch {
                "invalid_client" or "unauthorized_client" => "Check the public desktop application registration and localhost redirect.",
                "invalid_scope" => "The application is not authorized for the requested permissions.",
                "invalid_grant" or "interaction_required" => "Consent or a new sign-in is required.",
                _ => "Microsoft declined the token request."
            });
        }
        return result;
    }
}
