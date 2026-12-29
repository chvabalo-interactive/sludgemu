# sludgemu desktop

## Run modes

- Open `sludgemu.exe` for the desktop library (Tauri 2, React and TypeScript).
- **Play** starts an isolated `sludgemu-runtime.exe` with structured session data.
  **Achievements** uses a separate metadata-only invocation without starting the game.
- Use `sludgemu-cli.exe` for [command-line launches](../docs/USAGE.md).
  Legacy calls to `sludgemu.exe` with arguments run the CLI without opening a WebView.

## Achievements

Connect your Xbox profile under **Accounts**. The launcher then fetches each
game's achievement names, Gamerscore, rarity and images from Xbox Live with
that sign-in. The Xbox Live token is passed only to the emulator, never to the
saved profile or webview.

Select a game and click **Achievements** beside Play to see local unlocks
and Gamerscore, even when the game isn't running. The launcher and overlay
share the same [offline catalog and progress](../docs/OVERLAY.md#local-achievements).

**Friends**, in the same window, lists the hours and headline stats your Xbox
friends have in the game. Opening it asks Xbox Live for your friends list and
their stats; nothing is sent about your play, and nothing is stored.

## Save data

**Saves → Local** shows the XGameSave storage for the profile used by Play,
without contacting Xbox. It identifies the title and storage providers, and can
open the profile's existing save folder or create a verified independent backup
in `save_backups/local/<profile>` below that title's runtime data folder. The
backup preserves file contents, modification times, provider directories, and
older or incomplete versions. Its `saves/<profile>` layout is suitable for
manual recovery. Backups never replace existing saves or another backup. Close
all games before copying; automatic restore is not implemented. Titles without
a unique valid Xbox title ID cannot use the shared `unknown` folder here.

**Saves → Xbox cloud** lists the game's saves in the Xbox cloud of the connected
profile and copies the chosen ones into that profile's local saves. Start the
game once before, so that its save folder exists. Local saves that would be
replaced are first copied to `save_backups` in the game's data folder. The cloud
copy is only read: play in sludgemu is never uploaded. Offline Play data is not
merged with the connected Xbox profile's saves.

## Accounts

Open **Accounts → Sign in with Microsoft** and finish in the system browser.
**Switch account** replaces the saved session after a successful login.
**Sign out** removes this PC's saved session, not browser cookies or server
consent. The launcher restores the session on startup and refreshes it while
open. Refresh grants are protected for the current Windows user with DPAPI
under `%LOCALAPPDATA%\\sludgemu\\accounts`, not in `launcher.json`.
Only run trusted software: DPAPI does not isolate processes running as you.

**Connect Xbox** requests a separate grant. Select the same Microsoft account.
Gamertag, gamerpic and XUID depend on Xbox service authorization and availability.
**Play** passes the selected profile to the runtime through a private launch pipe,
not a token, browser cookie or refresh grant. With Microsoft alone you get a
separate local save folder but no Xbox ID. Connecting Xbox selects the Xbox
profile's save folder and makes its identity available to the guest. The
virtual controller follows that user. Neither grant authorizes title services.
Signing out or switching accounts notifies running sessions without changing
ownership of open saves. Launch again to use the new account.
To use the original local player, sign out or select **Always use my offline saves**.
A failed restore does not silently select different saves.
Only builds with the local Windows GDK provider offer **Launch with Xbox sign-in**.
For a trusted game this explicitly opts into the
[separate Windows GDK flow](../docs/USAGE.md#xbox-sign-in) for one launch.
With a connected Xbox profile this asks Windows to authenticate that same user.
Without one, Windows offers its own picker. Neither mode substitutes a launcher
token for a title credential.

Keep the `account` folder beside the launcher. CMake publishes the helper
with its own .NET runtime; players do not need a separate .NET installation.
The registration is a public mobile/desktop client with personal
Microsoft accounts enabled and `http://localhost` as the redirect. It needs
delegated Microsoft Graph `User.Read` and `offline_access` consent, not a
client secret. Xbox uses `XboxLive.signin` and `XboxLive.offline_access` in a
separate request. Graph consent does not grant Xbox service access.

## What it does

- Artwork-first library: a responsive, virtualized landscape tile grid
  (16:9 artwork, publisher/version subtitles, hover/focus Play). With
  exactly one game and no search, the library instead features that game:
  title and publisher, wide artwork, then a compact Play button with
  game-settings (gear) and manage actions — no duplicate tile and no
  technical table. Clicking a tile opens a detail dialog (artwork, Play,
  gear, manage); the gear opens the per-game settings page, and the
  manage action leads to technical information and removal. Titles are
  executable or package-folder based, resolved from
  `MicrosoftGame.Config`, or from `AppxManifest.xml` for first-generation
  Xbox One packages, which have no config. An unpacked package that keeps
  the title in a subfolder is found from its outer folder. Title folders are read-only for the launcher:
  metadata is parsed in memory, artwork is copied to the app cache, and
  nothing is written into the package. Empty and search-empty states
  offer the same single **Add game** picker (executable or folder).
- Desktop Settings and the overlay share display, upscaling and startup preferences
  with the CLI. Automatic upscaling follows the native preference, initially DLSS
  Quality where supported and FidelityFX otherwise. Explicit per-game choices
  apply to that launch only. Each new game profile stores only explicitly changed
  fields. Untouched fields follow global settings live, and individual resets return
  those fields to the globals. **Use global settings** removes all game overrides.
  Older full profiles retain their previously saved values (including defaults they
  captured); reset fields individually or reset the profile to start inheriting.
  Configuration v3 keeps a pre-migration `launcher.v1.0.bak` / `launcher.v2.0.bak`
  copy (or the next available suffix). Unsaved
  edits are never silently discarded: leaving a dirty page asks first,
  and Play auto-saves. Settings includes an optional **Install DLSS** action;
  read the [upscaling instructions](../docs/USAGE.md) before installing.
- Overlay startup activation is an environment setting only: per game you
  can choose Inherit / On / Off. On sets `SLUDGE_OVERLAY=1`, Off sets
  `SLUDGE_OVERLAY=0`, Inherit leaves the environment untouched. There is
  no overlay command-line flag.
- Settings → Shortcuts chooses the two in-game hotkeys: Performance
  overlay (default `Insert`) and Settings panel (default `Home`), from
  `Insert`, `Home` and `F2`–`F8`. `F1` (GameInput menu), `F9` (frame dump)
  and `F10` (system menu) are reserved and never offered. The same key for
  both is rejected in the UI and re-validated in Rust; the pair is saved
  in `launcher.json` under `hotkeys` and always passed on launch as
  `SLUDGE_OVERLAY_KEY` and `SLUDGE_SETTINGS_KEY`.
- Shader cache/backend and DXIL validation map to the existing
  `SLUDGE_SHADER_CACHE`, `SLUDGE_SHADER_BACKEND` and `SLUDGE_DXIL_VALIDATE`
  variables. The Xbox Live token for achievement lookups is supplied
  privately to the emulator. Use **Open logs folder** in Settings for
  troubleshooting; review logs before sharing them.
- Play revalidates the stored executable against the package and sends a
  versioned request to the native host over a private pipe, not a command line.
  The library shows actual startup stages, including shader preparation when
  enabled. On title entry the desktop releases its WebView. A native monitor
  restores the library on exit and reports startup failures and crashes.

## Security model

- The frontend holds title **ids** only. Rust commands never accept a path
  from JavaScript after import; the file/folder pickers run in Rust
  (`add_title_from_picker`) and return the stored entry.
- Paths are canonicalized (symlinks resolved) and the Windows verbatim
  prefix is stripped before the native 260 UTF-16 code-unit `MAX_PATH`
  limit is checked for both the title path and the executable path built
  from it.
- `MicrosoftGame.Config` and `AppxManifest.xml` are read-only input. The executable they list
  must be a plain file name, and the canonical executable must stay inside
  the package folder.
- Artwork candidates are fixed file names in the package root (plus
  root-level `*Logo*` images). Each candidate is canonicalized and must
  remain inside the package directory; symlinks escaping it are skipped.
  Cache files are named by title id only, under the app cache directory.
- Tauri capabilities grant only the custom titlebar window controls and
  resize events. There are no fs, shell, http, opener or dialog plugin
  permissions, and the content security policy allows only local assets
  plus `data:` images and the Tauri IPC endpoints
  (`ipc:` and `ipc.localhost`) that `invoke()` uses on Windows.

## Performance notes

- The library grid is virtualized by row (responsive columns, overscan);
  artwork
  loads lazily through an intersection observer, prefers the manifest
  ShellVisuals splash/wide artwork, and is cached per session (count- and
  byte-bounded) and on disk.
- Production bundle budget is enforced on every build by
  `scripts/check-bundle.mjs` (raw bytes): JS total 600 kB, largest JS
  chunk 450 kB, CSS 120 kB, fonts 700 kB. It also fails the build if the
  bundle references a remote URL. No CDN is used at runtime.
- Inter is bundled locally as WOFF2 instances (Regular, Medium,
  SemiBold) generated from the official Inter variable font with
  fonttools; OFL license in `src/assets/fonts/LICENSE.txt`. The
  package separately ships the whole runtime `assets/fonts` TTF set.

## Build and test

The normal build is the repository-root CMake build, which also builds
the desktop: the default build produces `sludgemu.exe`, `sludgemu-cli.exe`
and `sludgemu-runtime.exe` alongside each other and requires Node.js
(with npm) and an MSVC-target Rust toolchain (`cargo`/`rustc` for
`x86_64-pc-windows-msvc`) and .NET SDK 10 or newer. For a native-only build, pass
`-DSLUDGE_BUILD_LAUNCHER=OFF` at configure time (for example
`cmake --preset ninja-release -DSLUDGE_BUILD_LAUNCHER=OFF`).

To build and test the launcher on its own, from this directory:

    npm ci --ignore-scripts
    npm test
    npm run build

`npm run build` runs `tsc`, Vite and the bundle budget check.
Rust unit tests (session configuration, path guards, config
parsing, base64):

    cargo test --manifest-path src-tauri/Cargo.toml

## Packaging

Build once with the launcher enabled. From the repository root, assemble
the resulting binaries and test the ZIP:

```powershell
.\launcher\scripts\package.ps1 -NativeDir build\ninja-release\bin -OutputDir build\sludgemu-windows-x64 -Zip
.\launcher\scripts\test-package.ps1 -Zip build\sludgemu-windows-x64.zip
```

For Visual Studio use `build\vs2026\bin\RelWithDebInfo`. If you omit
`-NativeDir`, exactly one release build must be present. The assembler
never clears a directory or overwrites a ZIP. It uses CMake's native
manifest, the built launcher and account helper, and license texts from
the locked dependency trees. Leave these trees in place until packaging
finishes. Missing required files stop assembly. The only setup download
during packaging is Microsoft's signed Evergreen WebView2 bootstrapper.
On a PC without WebView2, allow it to download the runtime when prompted.

Hosted Windows CI runs the native CPU suite, executable decoder, achievements,
launcher and account tests, then checks the ZIP on pull requests and pushes to
`main`. Its software adapter cannot validate hardware rendering. Before tagging,
configure with `cmake --preset ninja-release -DSLUDGE_BUILD_TESTS=ON -DSLUDGE_RUNTIME_TESTS=ON`, build
with `cmake --build --preset ninja-release` and run `ctest --preset ninja-release -V`
on a supported GPU. Check the shader comparisons and any skipped cases.
Pushing a `v*` tag publishes that
run's tested ZIP, matching `sludgemu-source.zip` and `SHA256SUMS.txt`.
Manual runs build artifacts without publishing. To check a download,
compare `Get-FileHash .\sludgemu-windows-x64.zip` with `SHA256SUMS.txt`.
No title files, local GDK provider or NVIDIA runtime are part of the ZIP.

## Screenshots and automation

Visual checks use OS-level capture instead of WebView2 CDP: with ways
that resolve the window, `PrintWindow` with `PW_RENDERFULLCONTENT`
captures the WebView2 surface correctly, and UI Automation can drive
the interface (for example pressing Play in a scripted handoff). Note
that `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=...`
does NOT enable CDP here — verified against the packaged build, Wry
sets the browser arguments explicitly (visible in the
`msedgewebview2.exe` command line), which overrides the environment
variable. No debugging port is opened by the shipped launcher.

## Data locations

- Shared settings: `%LOCALAPPDATA%\sludgemu\settings.ini`. On migration,
  existing native preferences win over conflicting desktop defaults.
- Library, game profiles, desktop-only defaults and overlay/settings shortcuts:
  `launcher.json` in the Tauri app data directory for
  `dev.sludgemu.launcher` (written atomically by Rust).
- Artwork cache: the Tauri app cache directory, `artwork/` subfolder,
  files named by title id.

## Dependency pinning

Frontend dependencies are pinned exactly in `package.json` with a
committed `package-lock.json`; Rust direct dependencies are pinned
exactly in `src-tauri/Cargo.toml` with a committed `Cargo.lock`.
The components in `src/components/ui/` are copied verbatim from the
shadcn/ui registry (new-york style); see `THIRD_PARTY_LAUNCHER.md`.
App icons are the project-supplied `sludgemu16/32/64/128.png` files kept
in the shared `assets/icons/` directory at the repository root and
referenced by `tauri.conf.json`; the generated
`src-tauri/icons/icon.ico` embeds the supplied 16/32 PNGs, and the
titlebar logo imports the supplied 128 px PNG from `assets/icons/`.
