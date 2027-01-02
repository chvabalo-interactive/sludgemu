# In-game settings and performance overlay

The settings menu and the performance HUD open independently. Closing either leaves the
other as it was. Both start hidden unless the HUD is enabled at launch.

## Shortcuts

| Input | Effect |
|---|---|
| `SLUDGE_OVERLAY=1` environment variable | HUD shown from the first frame |
| `Insert` | show or hide the HUD |
| `Home` | open or close the settings panel |
| `F11` / `Alt+Enter` | fullscreen (existing window behaviour) |
| `F12` | debugger frame capture (existing behaviour) |

Change the two menu and HUD shortcuts in desktop Settings. For CLI launches, set
`SLUDGE_OVERLAY_KEY` and `SLUDGE_SETTINGS_KEY` to different keys from `Insert`, `Home`
and `F2` through `F8`. Invalid or conflicting bindings restore the default pair.

The HUD takes the mouse only while the settings panel is open: drag anywhere on the
visible HUD to move it. It stays where you put it after the panel closes and remembers
the position on restart. With settings open, mouse clicks go to the menu instead of the
game; other keyboard input still goes to the game.

## What's on it

- Native FPS and average frame time from the game's presents
- A frametime graph
- RAM (this process) and GPU memory. A discrete adapter shows VRAM usage against the OS budget. A unified adapter shows usage against the driver's dedicated figure; the OS budget includes shared system memory and is a memory-detail row named GPU budget, not VRAM
- Streaming rate (DirectStorage requests and data per second)

Super Resolution does not generate frames. There is no generated FPS counter.

## Shader compilation notice

**Compiling shaders (6)** means six shader or pipeline builds are still needed by live
draws or dispatches. Background work only counts once the game needs it. Multiple draws
waiting on the same build count once. Cache hits don't count. When the last job finishes,
**Recent shader activity** stays visible for 750 ms so you can see it after a stalled frame resumes.
The notice works even with the performance HUD and settings panel closed.

Change **Shader compilation position** in desktop Settings to move the notice from
top-center. This preference applies to all games, including direct CLI launches.

The shared `settings.ini` key `shader_notice_position` accepts `0` for bottom-center,
`1` for bottom-left, `2` for bottom-right, `3` for top-center, `4` for top-left, and `5`
for top-right. Removing the key restores top-center.

## Local achievements

Open **Home → Achievements** to view progress. **Preview notification** plays the standard
trophy and **Preview rare** plays the animated diamond. Neither changes progress.
Unlock notifications work with the HUD and settings closed. They use a native animated
green badge that expands into a two-line capsule, holds the achievement name and Gamerscore,
then retracts. Actual unlocks remain queued one at a time.

Choose **Achievement toast position** in the desktop launcher settings to use bottom-center,
bottom-left, bottom-right, top-center, top-left, or top-right for all titles. **Game default**
(the default) follows the title's notification-position hint, which starts at bottom-center.
An explicit user choice takes precedence over that hint and remains fixed for the duration
of each notification. The optional shared `settings.ini` key `achievement_toast_position`
stores the explicit position as 0–5 in that order; removing the key restores Game default.

Add `"rare": true` to a `definitions.json` entry for the diamond and rare sound. Rarity is
independent of medal tier. Without a rarity flag, unlocks use the standard trophy.

For custom sounds, place your own PCM WAV files named `achievement.wav` and
`achievement-rare.wav` in `%LOCALAPPDATA%\sludgemu\`. No source rebuild is needed.
Use short, ordinary uncompressed PCM clips (for example 16-bit, 44.1 kHz). An MP3 file
renamed to .wav does not qualify: export actual PCM WAV from your audio editor. For a
successfully started ordinary PCM WAV with a known duration longer than the 10.5-second
animation (up to 30 seconds), the next queued notification waits for its audio tail
plus a small playback guard. The visual animation remains unchanged. Missing files use
the built-in chime. Keep local sounds separate from a distributed build unless you
have redistribution rights to them.

Combine a medal filter with **Locked**, **In progress** or **Unlocked**. Locked includes
partially completed achievements. The summary always covers all known achievements.

Medals are local, not Xbox rarity. By default, 1–19 G is Bronze, 20–49 G Silver, 50–99 G Gold
and 100 G or more Platinum. Missing or zero scores are Unranked. To override a medal, add
`"tier": "gold"` to an entry in `definitions.json` (bronze, silver, gold or platinum).
Changing a medal doesn't change Gamerscore or progress.

Games report achievement IDs and percentages to the local Xbox Live service. Progress
is local to this PC, title and profile, not synced to Xbox. Server-evaluated events aren't supported.
Without a catalog, direct updates appear by ID. Games that check a catalog before reporting
progress need matching definitions.

**Automatic metadata (optional).** Connect your Xbox profile in the launcher's
**Accounts** page. Select a game and click **Achievements** to see its list without
playing. On the first lookup without a catalog, sludgemu requests the title's
definitions from Xbox Live with that sign-in before starting the game. No local progress
is sent and no remote unlocks are imported. Without a connected Xbox profile, including
direct command-line launches, no lookup is made. An unavailable or incomplete response
leaves local progress usable.

Names, locked and unlocked descriptions, Gamerscore, secret flags and any supplied rarity
are requested in English (`en-US`) and cached in `openxbl.en-US.json` next to `progress.json`.
The launcher and unlock notifications share this cache. Older `openxbl.json` files are left
untouched and are not used; launch once with an Xbox profile to fetch English metadata.
Rarity percentages are a snapshot, not a live player count. To refresh, remove only
`openxbl.en-US.json` before the next online launch. A manual `definitions.json`
takes priority and prevents requests.

With an Xbox profile connected, sludgemu also downloads achievement thumbnails from Xbox's image
server. A text-only English catalog upgrades automatically the next time you're online.
The launcher and in-game list use the saved images offline, hide secret artwork until
unlock, and show a medal or trophy if an image is unavailable. Unlock banners keep
their trophy and rare diamond animations.

To supply names and scores manually, put `definitions.json` in
`%LOCALAPPDATA%\sludgemu\<title ID>\achievements\` before launch. Use the game's actual
IDs and lowercase service configuration ID. Example format:

```json
{
  "serviceConfigId": "12345678-1234-1234-1234-123456789abc",
  "achievements": [
    {"id": "1", "name": "First steps", "description": "Finish the tutorial", "score": 10, "secret": false}
  ]
}
```

The emulator maintains `progress.json` separately for the offline profile and
`progress.<16-digit XUID>.json` for each linked Xbox profile. Existing unqualified
progress stays with the offline profile; it is not silently assigned to an Xbox account.

## Saved preferences

Desktop Settings, the CLI and the overlay share `%LOCALAPPDATA%\sludgemu\settings.ini`.
Game overrides and CLI options apply to the current launch. Changing one setting in
the overlay saves that preference without copying unrelated overrides into the defaults.
Window mode, output resolution, VSync and HUD appearance change immediately.
**Match window** follows the client size. Fixed presets fit the output into the selected
dimensions without stretching the image. **Active output** shows the actual buffer size.
This changes the final presentation, not the game's internal rendering resolution.
Disabling VSync allows tearing where supported; it does not remove a game's frame cap.
With [Streamline](USAGE.md#dlss) available, you can switch between DLSS Super Resolution
and FidelityFX without restarting. An explicit `--upscaler=fsr` launch skips Streamline,
as does an explicit FSR game override. Choose Automatic in the game profile to
follow the saved preference and allow in-game switching.

**Graphics → Upscaler** selects AMD FSR or NVIDIA DLSS. Each remembers its own
**Upscaling mode**: Automatic, Quality, Balanced, Performance or Ultra Performance.

- DLSS applies the preference on the next compatible upscale. Automatic prefers Quality.
  The last evaluation shows the mode actually used, which depends on the game's render size.
- FSR applies at the next launch, when the game asks FidelityFX for a render size or
  scale ratio. Automatic preserves the game's request. Games that choose their own
  dimensions are normally unaffected.

When a valid local render-scale compatibility profile matches the launched
build, the selected upscaling mode overrides the title's internal 3D render
scale at the next launch. Automatic keeps the title's default scale, and window
resolution remains independent. See [COMPAT_PROFILES.md](COMPAT_PROFILES.md) for
the profile format and safety checks.

Pipeline warm-up, GPU diagnostics and frame logging take effect at the next launch.
Explicit launch flags take precedence without rewriting the saved preferences.

## Files it needs

Next to the native hosts (the build puts them there; keep them when redistributing):

- `assets/fonts/Inter-Regular.ttf`, `Inter-SemiBold.ttf` (Medium is no longer loaded)
- `assets/fonts/LICENSE.txt` (Inter, SIL Open Font License 1.1)
- `assets/licenses/imgui-LICENSE.txt` (Dear ImGui, MIT)
- `assets/licenses/implot-LICENSE.txt` (ImPlot, MIT)

If a font file is missing, the HUD falls back to a built-in font and the log says so.

### Optional private artwork

The normal build uses SludgeMu's own project logo and original vector
fallbacks. Developers can optionally import their own or otherwise authorized
local trophy/Gamerscore artwork and animated rare badge. The logo is always
SludgeMu's: the importer does not accept an Xbox-logo replacement.

For the guided Windows workflow, run this from a SludgeMu source checkout:

```powershell
powershell -NoProfile -File .\tools\Import-Toast-Art.ps1
```

The wizard asks for the two trophy files (SVG or PNG) and the rare strip PNG,
including paths containing spaces. It detects Python 3.10+ and Inkscape, or
asks for their installed executable locations. Install Pillow if prompted.
It stages temporary copies under the expected names and cleans them up,
asks before replacing existing importer-generated artwork, and can configure
and build `ninja-release` with optional native unit tests. That build needs
Visual Studio 2026 with C++/Clang, CMake and Ninja (and Node.js, Rust and .NET
for the full launcher); see the [build instructions](../README.md#building-from-source).
The Ninja toolchain finds Visual Studio using `vswhere`; use a Developer
PowerShell if CMake or the necessary build tools are not on PATH. The output
is in `build/ninja-release/bin/`. The wizard does not launch a game, commit
or push files, or change the project's logo. Imported custom Gamerscore art
is reset to the built-in glyph when replacing via the three-file wizard.

For the manual workflow or an optional custom Gamerscore icon, in a local
folder (outside the checkout), place any of:

- `G.svg` or `G.png`: Gamerscore icon.
- `trophy_full.svg` or `trophy_full.png`: trophy with handles.
- `trophy_no_handles.svg` or `trophy_no_handles.png`: trophy cup.
- `spritesheet.png`: an opaque horizontal strip of 147 square frames, either
  11025 × 75 pixels (75 px frames) or 22050 × 150 pixels (2× source).

Use simple, standalone path/shape SVGs with a viewBox, or transparent square
PNGs up to 1024 × 1024. The build tool rejects active SVG content and external
references. PNG inputs need Pillow; SVG inputs additionally need a locally
installed Inkscape. Neither is required by the normal build or runtime.
From the repository root, using Python 3.10+:

```powershell
py -3 -m pip install Pillow
py -3 tools/import_toast_art.py "C:\Games\MyToastArtwork"
```

If Inkscape is not on PATH, pass `--inkscape "C:\Program Files\Inkscape\bin\inkscape.exe"`.
Use `--replace` only to replace the importer's own prior generated payload.
The tool works offline on the named local files; it does not fetch artwork.

Rebuild the native host and launcher after importing. The generated
`src/gpu/private_toast_assets/packed_art.h` supplies rasterized masks and a
packed rare badge to the one-time font atlas initialization. A supported
single-path G SVG additionally supplies
`launcher/src/components/private-toast-assets/gamerscore.ts` at launcher build time.
Missing/unsupported art falls back to native drawing, and a complex G SVG
uses the original launcher glyph. No runtime SVG parsing, per-frame decode,
download, or extra gameplay thread is involved.

The generated directories and `assets/private-toast-preview/` staging folder
are deliberately ignored by Git. To return to the public fallback build,
remove the two generated files (if present) and clean-rebuild both hosts and
launcher. Do not force-add user-supplied artwork or audio to a distribution
without verified redistribution rights and appropriate license notices.
