using System.Drawing;
using System.Drawing.Imaging;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal record Session(string Id, string Refresh, string? XboxRefresh, Guid Generation = default)
{
    // One session may have several running guests. Signal the old handles, never replace
    // their identity with the next account or write grants to a shared profile file.
    internal void NotifySignOut()
    {
        if (Generation != Guid.Empty &&
            EventWaitHandle.TryOpenExisting($@"Local\sludgemu.SignOut.{Generation:N}", out var signal)) {
            using (signal) signal.Set();
        }
    }
}
internal record Profile(string Id, string Name);
internal record XboxProfile(ulong Xuid, string Tag, string? Picture, string Modern, string Suffix, string Unique);

internal static class Vault
{
    internal static Session? Read(string path)
    {
        byte[] cipher;
        try { cipher = File.ReadAllBytes(path); }
        catch (FileNotFoundException) { return null; }
        catch (DirectoryNotFoundException) { return null; }
        var plain = ProtectedData.Unprotect(cipher, null, DataProtectionScope.CurrentUser);
        try {
            var session = JsonSerializer.Deserialize<Session>(plain);
            if (string.IsNullOrEmpty(session?.Id) || string.IsNullOrEmpty(session.Refresh))
                throw new CryptographicException();
            return session;
        } finally { CryptographicOperations.ZeroMemory(plain); }
    }

    internal static void Save(string path, Session session)
    {
        var plain = JsonSerializer.SerializeToUtf8Bytes(session);
        byte[] cipher;
        try { cipher = ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser); }
        finally { CryptographicOperations.ZeroMemory(plain); }
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string next = path + ".new";
        try {
            File.WriteAllBytes(next, cipher);
            File.Move(next, path, true);
        } finally { File.Delete(next); }
    }

    internal static void Forget(string path)
    {
        try { File.Delete(path + ".new"); File.Delete(path); }
        catch (DirectoryNotFoundException) { }
    }
}

internal static class Broker
{
    static string Required(this JsonElement json, string key) =>
        json.TryGetProperty(key, out var item) && item.GetString() is { Length: > 0 } text
            ? text : throw new AccountError("Incomplete account response. Please sign in again.");

    static string RefreshValue(JsonElement token, string? previous) =>
        token.TryGetProperty("refresh_token", out _) ? token.Required("refresh_token") :
        previous ?? throw new AccountError("No refresh grant. Allow offline access to save this session.");

    static async Task<Profile> Me(JsonElement token)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, "https://graph.microsoft.com/v1.0/me?$select=id,displayName");
        request.Headers.Authorization = new("Bearer", token.Required("access_token"));
        using var response = await OAuth.Http.SendAsync(request);
        if (!response.IsSuccessStatusCode) throw new AccountError("Microsoft profile unavailable. Check delegated User.Read consent.");
        var me = await response.Content.ReadFromJsonAsync<JsonElement>();
        return new(me.Required("id"), me.Required("displayName"));
    }

    static async Task<JsonElement> XboxRequest(string url, object body, string failure)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, url) { Content = JsonContent.Create(body,
            options: JsonSerializerOptions.Default) }; // Xbox contract uses case-sensitive property names.
        request.Headers.Add("x-xbl-contract-version", "1");
        using var response = await OAuth.Http.SendAsync(request);
        if (!response.IsSuccessStatusCode) throw new AccountError(failure);
        return await response.Content.ReadFromJsonAsync<JsonElement>();
    }

    internal static XboxProfile ParseProfile(JsonElement json)
    {
        var users = json.GetProperty("profileUsers");
        if (users.GetArrayLength() != 1 || !ulong.TryParse(users[0].Required("id"), out ulong id) || id == 0)
            throw new AccountError("Xbox did not return a unique profile.");
        string? tag = null, picture = null;
        string modern = "", suffix = "", unique = "";
        foreach (var item in users[0].GetProperty("settings").EnumerateArray()) {
            switch (item.Required("id")) {
                case "Gamertag": tag = item.Required("value"); break;
                case "ModernGamertag": modern = item.GetProperty("value").GetString() ?? ""; break;
                case "ModernGamertagSuffix": suffix = item.GetProperty("value").GetString() ?? ""; break;
                case "UniqueModernGamertag": unique = item.GetProperty("value").GetString() ?? ""; break;
                case "GameDisplayPicRaw":
                    if (item.TryGetProperty("value", out var value) && Uri.TryCreate(value.GetString(), UriKind.Absolute, out var uri)
                        && uri.Scheme == "https" && uri.IsDefaultPort && uri.UserInfo == "" && uri.Host.EndsWith(".xboxlive.com", StringComparison.OrdinalIgnoreCase))
                        picture = uri.AbsoluteUri;
                    break;
            }
        }
        return new(id, tag ?? throw new AccountError("Xbox gamertag unavailable."), picture, modern, suffix, unique);
    }

    static async Task<(XboxProfile, string)> XboxMe(JsonElement token)
    {
        var user = await XboxRequest("https://user.auth.xboxlive.com/user/authenticate", new {
            RelyingParty = "http://auth.xboxlive.com", TokenType = "JWT",
            Properties = new { AuthMethod = "RPS", SiteName = "user.auth.xboxlive.com", RpsTicket = "d=" + token.Required("access_token") }
        }, "Xbox user authorization denied for this application.");
        var service = await XboxRequest("https://xsts.auth.xboxlive.com/xsts/authorize", new {
            RelyingParty = "http://xboxlive.com", TokenType = "JWT",
            Properties = new { SandboxId = "RETAIL", UserTokens = new[] { user.Required("Token") } }
        }, "Xbox services did not authorize this application or account.");
        string hash = service.GetProperty("DisplayClaims").GetProperty("xui")[0].Required("uhs");
        using var request = new HttpRequestMessage(HttpMethod.Get,
            "https://profile.xboxlive.com/users/me/profile/settings?settings=Gamertag,GameDisplayPicRaw,ModernGamertag,ModernGamertagSuffix,UniqueModernGamertag");
        request.Headers.Add("x-xbl-contract-version", "2");
        string authorization = "XBL3.0 x=" + hash + ";" + service.Required("Token");
        request.Headers.Add("Authorization", authorization);
        using var response = await OAuth.Http.SendAsync(request);
        if (!response.IsSuccessStatusCode) throw new AccountError($"Xbox profile: HTTP {(int)response.StatusCode}.");
        return (ParseProfile(await response.Content.ReadFromJsonAsync<JsonElement>()), authorization);
    }

    // Hand the webview only a bounded inline image, never a remote URL, token or clickable scheme.
    static async Task<byte[][]> Gamerpic(string url)
    {
        try {
            using var response = await OAuth.Http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
            if (!response.IsSuccessStatusCode)
                throw new AccountError($"Gamerpic: HTTP {(int)response.StatusCode}.");
            string? type = response.Content.Headers.ContentType?.MediaType;
            if (type is not ("image/jpeg" or "image/png"))
                throw new AccountError("Gamerpic: unexpected image format.");
            // The raw 1080px image can exceed the JSON client's 1 MiB cap. Bound this download
            // separately, then expose only a thumbnail to the webview and GDK-sized PNGs to XUser.
            const int limit = 8 * 1024 * 1024;
            if (response.Content.Headers.ContentLength > limit)
                throw new AccountError("Gamerpic exceeds the image download limit.");
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            await response.Content.LoadIntoBufferAsync(limit, deadline.Token);
            using var data = await response.Content.ReadAsStreamAsync(deadline.Token);
            using var image = Image.FromStream(data);
            if (image.Width > 4096 || image.Height > 4096)
                throw new AccountError("Gamerpic dimensions exceed the image limit.");
            return new[] { 64, 208, 424, 1080 }.Select(size => {
                using var resized = new Bitmap(image, size, size);
                using var png = new MemoryStream();
                resized.Save(png, ImageFormat.Png);
                return png.ToArray();
            }).ToArray();
        } catch (HttpRequestException ex) {
            throw new AccountError($"Gamerpic: {ex.HttpRequestError} ({ex.InnerException?.GetType().Name ?? "HTTP"}).");
        } catch (OperationCanceledException) {
            throw new AccountError("Gamerpic: download timed out.");
        }
    }

    static readonly CancellationTokenSource Cancel = new();
    static byte[][]? Pictures;
    static Session? Selected;

    // SMU1 is a one-launch identity snapshot, never an authorization grant. Microsoft-only
    // sessions get a domain-separated local save key, not an XUID, email or real name.
    internal static byte[] Snapshot(Session session, XboxProfile? xbox, byte[][]? pictures)
    {
        using var buffer = new MemoryStream();
        using var writer = new BinaryWriter(buffer);
        writer.Write("SMU1"u8);
        writer.Write(Encoding.ASCII.GetBytes(session.Generation.ToString("N")));
        writer.Write(xbox?.Xuid ?? 0);
        if (xbox == null) {
            writer.Write(SHA256.HashData(Encoding.UTF8.GetBytes("sludgemu:msa:" + session.Id)));
        } else {
            foreach (var tag in new[] { xbox.Tag, xbox.Modern, xbox.Suffix, xbox.Unique }) {
                var bytes = Encoding.UTF8.GetBytes(tag);
                writer.Write(bytes.Length);
                writer.Write(bytes);
            }
            for (int i = 0; i < 4; i++) {
                byte[] bytes = pictures?[i] ?? [];
                writer.Write(bytes.Length);
                writer.Write(bytes);
            }
        }
        return buffer.ToArray();
    }

    // One active account. Switching replaces it only after Microsoft has verified the new identity.
    // Never combine Microsoft Graph and Xbox scopes, or associate accounts based on display names.
    static async Task Run(string action, string path)
    {
        Session? old;
        try { old = Vault.Read(path); }
        catch (Exception ex) when (action == "signout" && ex is CryptographicException or JsonException) {
            Vault.Forget(path);
            return;
        }
        if (action == "signout") {
            Vault.Forget(path);
            old?.NotifySignOut();
            return;
        }
        bool login = action == "signin";
        if (!login && old == null) {
            if (action != "restore") throw new AccountError("Sign in with Microsoft first.");
            return;
        }
        var token = login ? await OAuth.SignIn(OAuth.Microsoft, Cancel.Token) : await OAuth.Refresh(old!.Refresh, OAuth.Microsoft);
        var profile = await Me(token);
        if (!login && old!.Id != profile.Id) throw new AccountError("Microsoft account changed. Sign in again.");
        bool same = old?.Id == profile.Id;
        Guid generation = same && old!.Generation != Guid.Empty ? old.Generation : Guid.NewGuid();
        var session = new Session(profile.Id, RefreshValue(token, same ? old!.Refresh : null),
                                  same ? old!.XboxRefresh : null, generation);
        Cancel.Token.ThrowIfCancellationRequested();
        if (session != old) Vault.Save(path, session);
        Name = profile.Name;
        if (!same) old?.NotifySignOut();
        if (session.XboxRefresh == null) Selected = session;
        if (action != "xbox" && session.XboxRefresh == null) return;
        try {
            var xbox = action == "xbox" ? await OAuth.SignIn(OAuth.Xbox, Cancel.Token) : await OAuth.Refresh(session.XboxRefresh!, OAuth.Xbox);
            string refresh = RefreshValue(xbox, action == "xbox" ? null : session.XboxRefresh);
            if (action == "xbox") {
                // Prove the second picker selected the same user using the pre-consented Graph resource.
                var check = await Me(await OAuth.Refresh(refresh, OAuth.Microsoft));
                if (check.Id != profile.Id) throw new AccountError("Different account selected. Choose the same Microsoft account for Xbox.");
            }
            var (identity, authorization) = await XboxMe(xbox);
            Cancel.Token.ThrowIfCancellationRequested();
            if (refresh != session.XboxRefresh) {
                var linked = session with { XboxRefresh = refresh,
                    Generation = session.XboxRefresh == null ? Guid.NewGuid() : session.Generation };
                Vault.Save(path, linked);
                if (linked.Generation != session.Generation) session.NotifySignOut();
                session = linked;
            }
            Selected = session;
            Xbox = identity;
            Authorization = authorization;
            if (identity.Picture != null) Pictures = await Gamerpic(identity.Picture);
        } catch (AccountError ex) { Error = "Xbox: " + ex.Message; }
    }

    static string Name = "", Error = "", Authorization = "";
    static XboxProfile? Xbox;
    static string Field(string value) => new(value.Take(160).Select(c => char.IsControl(c) ? ' ' : c).ToArray());

    public static async Task<int> Main(string[] args)
    {
        if (args is not ["restore" or "signin" or "signout" or "xbox"]) return 2;
        if (args[0] is "signin" or "xbox" && Console.IsInputRedirected) {
            // A newline means Cancel. EOF means the launcher exited during interactive consent.
            new Thread(() => {
                try { Console.ReadLine(); }
                catch (IOException) { }
                Cancel.Cancel();
            }) { IsBackground = true }.Start();
        }
        try {
            string dir = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.DoNotVerify);
            if (!Path.IsPathFullyQualified(dir)) throw new IOException();
            string path = Path.Combine(dir, "sludgemu", "accounts", "session.dpapi");
            // Serialize changes across instances; never restore over a concurrent sign-out.
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var guard = new FileStream(path + ".lock", FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
            await Run(args[0], path);
        } catch (AccountError ex) { Error = ex.Message; }
          catch (OperationCanceledException) { Error = Cancel.IsCancellationRequested ? "Sign-in canceled." : "Sign-in or network request timed out."; }
          catch (HttpRequestException) { Error = "Cannot reach the account service. Check your connection."; }
          catch (CryptographicException) { Error = "Cannot unlock this Windows session. Sign out to clear it."; }
          catch (IOException) { Error = "Account storage is busy or unavailable."; }
          catch (UnauthorizedAccessException) { Error = "Access denied to account storage."; }
          catch (System.ComponentModel.Win32Exception) { Error = "Cannot start the browser or local callback."; }
          catch (Exception ex) when (ex is JsonException or InvalidOperationException or KeyNotFoundException or IndexOutOfRangeException or FormatException or ArgumentException) {
              Error = "Unexpected account service response.";
          }
        // Bounded UTF-8 fields on a private pipe. No response body, address or exception details. The
        // launcher passes the Xbox Live authorization only to the runtime for achievement lookups.
        Console.OutputEncoding = new UTF8Encoding(false);
        Console.Write(JsonSerializer.Serialize(new {
            name = Field(Name), tag = Field(Xbox?.Tag ?? ""), xuid = Xbox?.Xuid.ToString() ?? "",
            picture = Pictures == null ? "" : "data:image/png;base64," + Convert.ToBase64String(Pictures[0]),
            snapshot = Selected == null ? "" : Convert.ToBase64String(Snapshot(Selected, Xbox, Pictures)),
            authorization = Xbox == null ? "" : Authorization,
            error = Field(Error)
        }));
        return Error.Length == 0 ? 0 : 1;
    }
}
