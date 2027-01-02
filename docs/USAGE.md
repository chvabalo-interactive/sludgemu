# Usage

Open `sludgemu.exe` to use the [desktop library](../launcher/README.md).
For direct launches, scripts or profiling, use the independent native CLI:

```powershell
.\sludgemu-cli.exe [options] PACKAGE_OR_EXE [-- title arguments]
```

`PACKAGE_OR_EXE` is a package directory or a title executable. Use `--`
to separate the title's arguments from sludgemu's options. The CLI does not
start or require the desktop app or WebView2. For compatibility,
`sludgemu.exe` with arguments forwards them to `sludgemu-cli.exe` before
starting a WebView. `sludgemu-runtime.exe` is reserved for desktop sessions;
it does not accept these command-line options.

Fullscreen is `F11` or `Alt+Enter`. The emulated console model defaults to
Series X on hosts with at least 24 GB RAM and 10 GB VRAM, and Series S
otherwise (override with `--model=`).

## Command-line options

| Option | Description |
|---|---|
| `--model=series-x` \| `--model=series-s` | Force the emulated console profile |
| `--kbm` | Give the title the keyboard and mouse, for titles that support them (see [Keyboard and mouse](#keyboard-and-mouse)) |
| `--console` | Open a live log console window |
| `--log-level=LEVEL` | `trace`, `debug`, `info` (default), `warn`, or `error` |
| `--frame-stats` | Log presents per second and the longest frame interval, every second |
| `--profile` | Write a Chrome-trace profile to `sludgemu_profile.json` beside the native executable |
| `--profile=PATH` | Write the profile trace to `PATH` |
| `--gpu-debug` | Enable the D3D12 debug layer and device removal reports (DRED) |
| `--gpu-dred` | Enable device removal reports without the D3D12 debug layer |
| `--gpu-serialize` | Wait for the GPU after every title submission (timing diagnostics) |
| `--no-store-patches` | Leave title code that stores to GPU-visible memory unpatched. By default, store instructions that keep hitting write-watched pages are redirected at run time so they stop faulting; use this switch if a title misbehaves with it |
| `--gpu-warp` | Run on the WARP software rasterizer instead of the GPU |
| `--upscaler=fsr` \| `--upscaler=dlss` | Override the saved upscaler; default DLSS Quality where supported (see [DLSS](#dlss)) |
| `--achievement-toast-position=POSITION` | Override the shared achievement toast position for this launch: `game-default`, `bottom-center`, `bottom-left`, `bottom-right`, `top-center`, `top-left` or `top-right` |
| `--no-warm-pipelines` | Start the title without preparing recorded pipelines first (see [Shader preparation](#shader-preparation)) |
| `--warm-all-pipelines` | Prepare every recorded pipeline first, used so far or not (see [Shader preparation](#shader-preparation)) |
| `--frame-dump` | Enable frame dumps; press `F9` in the title window to dump the next frame |
| `--frame-dump=DIR` | Frame dumps to `DIR` (relative paths resolve against the launch directory); default is `frame_dumps` beside the native executable |
| `--frame-dump-at=SECONDS` | Also dump the frame presented that many seconds after the title's first present; implies `--frame-dump` |
| `--break-on-stub` | Break into the debugger when an unimplemented import is called |
| `--dump-threads-after=SECONDS` | Log every thread's backtrace every `SECONDS` seconds (hang diagnosis) |
| `--watch-write=SPEC` | Log every write to an 8-byte-aligned location: `module.dll+0xRVA`, `0xADDRESS`, or `ldrentry:N` (the Nth, 1-based, entry of the native loader's load-order module list) |
| `--trace-exec=SPEC[,SPEC...]` | Log registers when up to 3 code locations execute; each is `module.dll+0xRVA` or `0xADDRESS` |
| `--xbox-sign-in` | Opt in, for this launch only, to the official Windows Xbox sign-in (see [Xbox sign-in](#xbox-sign-in)) |

## PIX performance captures

Build the optimized native host with optional Microsoft PIX events (off by default):

```powershell
cmake --preset vs2026 -DSLUDGE_PIX_EVENTS=ON
cmake --build --preset vs2026-release --target sludgemu-cli
```

Keep `WinPixEventRuntime.dll` beside the executable and point PIX at the matching
`build\vs2026\bin\RelWithDebInfo` PDBs. Launch `sludgemu-cli.exe` with the usual
title arguments, not the library UI. Use the same input script, save and cache
state for comparisons. Leave `--gpu-debug`, `--gpu-dred`, `--gpu-serialize`
and `--profile` off. Reconfigure with `-DSLUDGE_PIX_EVENTS=OFF` and rebuild
for a baseline without the additional events.

Start with a short **Timing Capture** over the target scene: GPU timings and
GPU memory, CPU samples (1 kHz), context switches and their stacks. Enable
file I/O for streaming; add page faults or virtual allocations in a separate
memory investigation. In PIX 2612.02, `--no-gpu-only-events` on
`pixtool take-new-timing-capture` also shows GPU event recording on CPU threads.
Those intervals measure recording, not GPU execution. Search for `SludgeMu/`;
D3D12 draw and dispatch names include translated shader keys. Title PIX events
remain separate. Use a single-frame **GPU Capture** for bindings, resources
and individual draws, not as a timing baseline.

## Keyboard and mouse

By default the keyboard plays the controller and the title sees neither a
keyboard nor a mouse. With `--kbm` the title gets both as such, and the
keyboard no longer plays the controller: use it with titles that support
keyboard or mouse on the console. Controllers keep working.

The console's message and error dialogs open as Windows dialogs, answered with the
keyboard, the mouse or a controller (A, B, left and right). The title gets no input
until then.

When a title opens the console's on-screen keyboard, sludgemu shows a text box:
type, then press Enter to accept or Esc to cancel. This needs `--kbm` too.

The mouse is hidden and held inside the window while the title has the focus.
`Alt+Tab` or the settings panel (`Home`) releases it. sludgemu keeps its own
shortcuts (`F11`, `F12`, `Alt+Enter` and the overlay keys).

Titles of the first Xbox One system get the keyboard through their window;
mouse input isn't available to them yet.

## DLC

Put each unpacked add-on package in a folder of its own, either beside the title's
package folder or directly inside it:

```
Games\
  Title\            the package you launch
    MicrosoftGame.Config
  Title Add-on\
    MicrosoftGame.Config
    ...
```

An add-on's `MicrosoftGame.Config` must have a `StoreId` of its own and name the title
it is for: the title's `StoreId` in `AllowedProducts`, or its package name in
`DesktopRegistration/MainPackageDependency`. Other folders are ignored. The title sees
installed add-ons as licensed, offline too, and finds their files under `G:\<StoreId>`.

With `--log-level=debug` the log names each add-on found at startup and each folder
passed over.

## Xbox sign-in

For a release ZIP use **Accounts → Sign in with Microsoft**, then **Connect Xbox**
with the same account. This selects a local save identity and permits authorized
achievement lookups. It does not sign a title into Xbox services. The following
native provider is a separate option for authorized developers.

The command line starts offline by default. To request native sign-in, pass
`--xbox-sign-in`; the opt-in applies to that launch only.

The sign-in support lives in a separate `sludgemu_account.dll` that must sit
next to the native hosts. The normal build and launcher package do not include
it. To build it locally, pass the local Windows GDK to CMake:

```powershell
cmake --preset vs2026 -DSLUDGE_GRDK="C:\path\to\GRDK\GameKit"
cmake --build --preset vs2026-release --target sludgemu
.\build\vs2026\bin\RelWithDebInfo\sludgemu-cli.exe --console --xbox-sign-in "C:\Games\Example"
```

The Windows host must be configured for a product you are authorized to run,
with the same Xbox title ID as the guest. A direct launch can read the host's
adjacent `MicrosoftGame.config` without WDApp registration. Registering a loose
build enables shell activation, not service authorization. A matching local ID
is only a prerequisite: user sign-in, sandbox access and service token issuance
are separate checks. Installing the SDK or signing into the Xbox app alone
does not provide that identity. sludgemu
does not register the guest's package or copy its configuration to the host.
Only run trusted titles: the title runs in the same process and can access the
signed-in account, and crash dumps from such a run are sensitive.

With `--xbox-sign-in`, the launch requires a successful native sign-in. If the
DLL is missing or sign-in fails, sludgemu shows an actionable dialog with the
error code and stops before running the guest. Omit the flag to play offline.
Saves are partitioned by XUID, with no migration of existing saves and no
cloud sync. Sign-in does not imply online play; online compatibility is not
claimed.

In launcher **Settings** or a game's profile, set **Local players** and
**Preferred LAN port**. Use the game's own LAN menu to host, discover and join.
Use different preferred ports on one PC; a game with hard-coded ports may need
separate hosts. Allow the game traffic on your trusted network. Local guests
have distinct session-local IDs, not Xbox accounts or independent cloud saves.

Without native sign-in, title WinHTTP requests to `*.xboxlive.com` and `*.playfabapi.com`
are routed directly to a loopback service, without a proxy or redirects. If the service cannot
start, or the local Xbox identity has signed out or is unavailable, the connection is refused
rather than forwarded to the real host. The service uses the original local player, or the
launcher's connected Xbox profile under its own gamertag and XUID. It covers
the profile, presence, privileges, privacy, achievements, text checks, the real-time
activity connection and the PlayFab login, for a player with no friends. Searches for
multiplayer sessions find none, and title storage is kept in `title_storage` in the title's
data folder. Joining sessions, invites, leaderboards and saved statistics aren't there:
titles get an error for them, and the log reports the service host and status (`live`, not
private request paths, queries or payloads). Requests to a publisher's own servers retain their
network destination and secure-defaults restrictions and get no Xbox token.

Offline here means no Xbox service session, not a network firewall. Games see
the device's actual network connectivity even without Xbox sign-in. This lets
games that support unauthenticated LAN play check for connectivity. Games can still require their own online sessions.

With the optional Windows GDK provider installed, a guest can query its preferred
local UDP port, subscribe to port changes, and use the runtime's TCP queue settings
and statistics without signing in. Windows can report an unlimited receive queue
while rejecting changes as unsupported. These local calls do not sign service
requests or grant multiplayer privileges.

For an authorized launch the title can request account selection through
XUser. Changing the selected user doesn't move open saves to the new account.
**Launcher → Accounts** offers a separate Microsoft browser login and optional
Xbox profile consent. Neither authorizes a title or supplies request signatures.
**Launch with Xbox sign-in** requests the same one-launch GDK flow as
`--xbox-sign-in`. Regular **Play** uses the selected launcher profile without
native sign-in. Choose **Use my offline saves for this launch** to play as the
original local player. See [launcher accounts](../launcher/README.md#accounts).

The runtime reads guest identity from the package's `MicrosoftGame.Config`, not
from the launcher's cached library entry. `TitleId` is eight hexadecimal digits.
The guest's package identity, executable ID and `MSAAppId` are not Windows host
registration. Do not copy the guest configuration beside the emulator. A missing
host title ID (`0x80070490` from `XGameGetXboxTitleId`) is a local lookup failure,
not a server denial or a check of whether you own the game.

For an Xbox-enabled product you control, associate the Windows host with its
Partner Center product using the MicrosoftGame.config Editor's Store Association
Wizard. Verify the registered `TitleId`, `MSAAppId`, identity and publisher, and
publish the Xbox services configuration to your test sandbox. For custom services,
configure the publisher's relying party and map its endpoint under **Xbox services
→ Gameplay settings → Single sign-on**. For PlayFab, follow the
[title association instructions](https://learn.microsoft.com/en-us/xbox/playfab/identity/player-identity/platform-specific-authentication/xbox-live-add-on).
Only the product owner can authorize its service integration. Adding Graph scopes
to the launcher does not authorize requests for another publisher's product.

## Environment variables

Set these before starting `sludgemu-cli.exe` (PowerShell: `$env:NAME = "value"`).

| Variable | Description |
|---|---|
| `SLUDGE_OVERLAY=1` | Show the in-game overlay from the first frame; see [OVERLAY.md](OVERLAY.md). Any value not starting with `0` enables it |
| `SLUDGE_PROFILE=1` | Enable profiling, as `--profile` |
| `SLUDGE_PROFILE_PATH=PATH` | Profile trace path, as `--profile=PATH` |
| `SLUDGE_SHADER_CACHE=0` | Disable the persistent shader disk cache (translated programs are not reused, there is no pipeline book or warm-up, DXIL stays resident in memory, large compute shaders cannot use isolated helpers, and pixel shader code stays resident for per-pixel quad-mask variants) |
| `SLUDGE_PSO_ADAPTIVE_RESERVE=0` | Disable adaptive per-class pipeline compile memory reserve estimation and keep the static size-based reserves |
| `SLUDGE_RENDER_SCALE_PROFILE=PATH` | Load an optional local render-scale compatibility profile JSON from `PATH` instead of the default per-title `compat\render_scale.json` (see [COMPAT_PROFILES.md](COMPAT_PROFILES.md)) |
| `SLUDGE_SHADER_BACKEND=dxil` \| `hlsl` | Shader backend (default `dxil`; `hlsl` sends every program through DXC; unknown values warn and use DXIL) |
| `SLUDGE_DXIL_VALIDATE=1` | Validate every DXIL program with `dxil.dll` when present |
| `SLUDGE_SHADER_DUMP=DIR` | Dump raw shader code and inputs (`.bin`, `.info`) plus translated HLSL (`.hlsl`) or the DXIL container (`.dxil`) there; retranslate offline with `shader_tool` |
| `SLUDGE_TARGET_TILES=0` | Disable shared tile backing for render targets and depth textures (whole desktop textures) |
| `SLUDGE_CAPTURE_FRAMES=FIRST[,COUNT[,STRIDE]]` | Save presented frames as BMP (`frame_NNNNNN.bmp`); `COUNT` defaults to 1, `STRIDE` to 1 |
| `SLUDGE_CAPTURE_DIR=DIR` | Directory for `SLUDGE_CAPTURE_FRAMES` output (default: current directory) |
| `SLUDGE_RENDERDOC_FRAME=N[,N...]` | Under RenderDoc or PIX, capture these frame numbers (up to 16). `F12` in the title window captures the next frame; PIX writes `sludgemu_frameN.wpix` beside the native executable, RenderDoc uses its own settings |
| `SLUDGE_TRACE_TEXTURES=WxH` | Log the life of textures of that size; pair with the next variable to also dump what each load read |
| `SLUDGE_TRACE_TEXTURES_DUMP=DIR` | Dump directory for `SLUDGE_TRACE_TEXTURES` loads |
| `SLUDGE_TRACE_SKIP=N` | With `--trace-exec`, skip the first `N` hits of each location before logging |
| `SLUDGE_TRACE_DUMP=BYTES` | With `--trace-exec`, also dump that many bytes at readable pointer registers |
| `SLUDGE_VA_HISTORY_DUMP=PATH` | Stream the virtual-address ownership history CSV to `PATH`; analyze it with `tools/correlate_va_history.py` |
| `SLUDGE_LOCAL_PLAYERS=1..4` | Local players. At 1, keyboard and pad share input. At 2–4, keyboard controls player 1 and GameInput pads pair with local guest seats in connection order. Native Xbox sign-in retains its own user selection. |
| `SLUDGE_LAN_PORT=0` or `1024..65535` | Preferred local UDP port (0: Windows choice). This does not redirect socket binds or change a game's discovery protocol. |
| `SLUDGE_PAD_SCRIPT=SCRIPT` \| `@PATH` | Replay scripted virtual-gamepad input for deterministic testing (see below) |

`SLUDGE_PAD_SCRIPT` tokens are `START_MS:BUTTON:HOLD_MS`, separated by
commas and/or whitespace, with `#` comments to end of line. An empty or `0`
hold means 200 ms. Buttons: `A B X Y MENU START VIEW BACK UP DOWN LEFT
RIGHT LB RB LS RS LT RT LS_UP LS_DOWN LS_LEFT LS_RIGHT RS_UP RS_DOWN
RS_LEFT RS_RIGHT`. Limits: 4096 events, 256 KiB script file.

## Settings and startup progress

Display, upscaler, achievement notification position, pipeline preparation and graphics
diagnostics preferences are shared with the desktop app through `%LOCALAPPDATA%\sludgemu\settings.ini`.
CLI options override the corresponding preferences for that run. Desktop
per-game profiles are used only for launches from the library. Adjusting
a setting in the in-game panel saves it to the shared preferences, not
to the desktop game's profile.

On desktop launches, the session screen shows startup stages reported by the
native host, including shader preparation when enabled. The WebView is
released as the runtime hands control to the title. When the native process
exits, the desktop reopens the library and reports the session result.

## Shader preparation

Shaders and pipelines are built in the background and cached for later runs.
A draw waits for its exact pipeline if compilation is still in progress.

Before startup, sludgemu prepares previously drawn graphics pipelines and
dispatched compute pipelines, then compute pipelines that were only created and
graphics pipelines created next to drawn ones. Past the dispatched ones it stops
after three minutes, and the next launch goes on.
**Translating shaders** rebuilds shaders from cached title code. **Preparing
shaders** populates the driver's cache, then uses the remaining preparation time
for previously drawn or dispatched pipelines that took longest to create. Even
loading a cached pipeline can take seconds. sludgemu keeps a limited set of
these objects ready for reuse. Startup stops adding batches when process memory
has grown by the compiler budget. Retention falls as free RAM or commit runs low.
During play, background workers continue unfinished requests as the title
uses prepared pipelines and memory becomes available.
If the driver rejects a recorded pipeline during helper preparation,
later launches with the same driver and shader generation leave it to the title
to create on demand. Use `--no-warm-pipelines` to skip preparation at startup
and compile on demand instead.

A pipeline that no earlier run used is compiled when the title first needs it,
which can freeze the picture for several seconds. To avoid that, launch once with
`--warm-all-pipelines` after a session that reached gameplay. Without a time limit,
it processes all recorded pipelines, including representative graphics pipelines
for large shaders. This can take many minutes even on a repeat launch: drivers
can discard compiled shaders, so the option recreates stored graphics pipelines
too. It does not keep every object in memory or cover unrecorded variants.
Close the window to stop. Completed disk cache entries carry over to later runs.

## Output locations

Beside the native executable that ran the title (`sludgemu-cli.exe` or
`sludgemu-runtime.exe`):

- `sludgemu.log` — runtime log (share only relevant, redacted excerpts)
- `sludgemu_crash.dmp` — crash dump, on crashes
- `sludgemu_profile.json` — profile trace, with `--profile`
- `frame_dumps\frame_YYYYMMDD_HHMMSS\` — frame dumps from `--frame-dump`, each with `index.txt`, `index.html`, and `thumbs.bin`
- `sludgemu_frameN.wpix` — PIX captures

Under `%LOCALAPPDATA%\sludgemu\TITLE_ID\`:

- `saves\` — title saves
- `storage\` — title storage
- `shader_cache\` — shader cache, code store, and recorded-pipeline data for warm-up

Frame BMP captures go to `SLUDGE_CAPTURE_DIR`, shader dumps to
`SLUDGE_SHADER_DUMP`, and texture dumps to `SLUDGE_TRACE_TEXTURES_DUMP`.

## DLSS

By default sludgemu tries DLSS Super Resolution through Streamline, preferring
Quality when the title's render size is in its supported range. The title still
chooses the render resolution. Other compatible DLSS modes are tried before
falling back to AMD FidelityFX. `--upscaler=fsr` skips Streamline entirely;
`--upscaler=dlss` requests DLSS even if the saved preference is FidelityFX.
Neither flag changes the saved preference.

The normal build and launcher package do not include the NVIDIA runtime.
In launcher **Settings**, review the NVIDIA terms, opt in and choose **Install DLSS**.
The launcher downloads the pinned official Streamline SDK, verifies its SHA-256
and installs only the production Super Resolution files and notices. If setup
cannot finish, FSR remains available. Use a fresh folder if unrelated NVIDIA
files are already present.

For a source build, after reviewing the [SDK licenses](../THIRD_PARTY.md#fetched-at-build-time),
you can instead close sludgemu and run `cmake --build --preset vs2026-release --target sludgemu-dlss`
(use your build preset). This installs the four production DLLs from the pinned SDK
beside the local executable. Restart with an Automatic or DLSS launcher profile.
Repeat for a new build folder or after updating the SDK.

## Sharing diagnostics safely

Logs, crash dumps, profile traces, frame captures, shader dumps, and VA
history files are diagnostic artifacts of a specific run: they can contain
the title's rendered frames and shader code, memory contents (including
save data), local paths, title IDs, and hardware details. Review a file
before sharing it, and share only the artifact a report needs. Never
include or link title files, keys, or GDK material; see
[Contributing](../README.md#contributing) in the top-level README.

