<div align="center">

<img src="docs/images/logo.png" alt="sludgemu" width="200">

### Xbox One and Xbox Series X|S compatibility layer for Windows
Supports NVIDIA and AMD.

[Getting started](#getting-started) · [Building from source](#building-from-source) · [Documentation](#documentation) · [Contributing](#contributing)

</div>

sludgemu runs Xbox One (Durango) and Xbox Series X|S code directly on an x64 CPU. It reimplements console APIs on Windows and translates graphics commands and shaders to Direct3D 12.

**Xbox One support is experimental.** sludgemu automatically selects the Xbox One X profile for detected Xbox One titles. It does not emulate the ESRAM found in the original Xbox One and Xbox One S.

> [!WARNING]
> **Early development.** Some titles are playable, but compatibility varies. A title may start but still hang, crash or render incorrectly.

## Getting started

You need **Windows 10 or 11 (x64)**, an **x86-64-v3 CPU** (including AVX2) and a **Direct3D 12 GPU** with feature level 12_1, Shader Model 6.6, mesh shaders, and enhanced barriers.

This repository includes no games or Microsoft GDK code or headers. Use only your own legally obtained, decrypted packages from trusted sources. Title code runs in a native runtime process, not in a sandbox.

1. Download `sludgemu-windows-x64.zip` from [Releases](https://github.com/chvabalo-interactive/sludgemu/releases), or [build from source](#building-from-source). Extract the entire ZIP into a new writable folder. Keep the executables, DLLs and asset folders together.
2. Open `sludgemu.exe` to open the desktop library. Before playing from a ZIP, read `Microsoft-runtime-terms.txt`. You must agree to these terms to use or redistribute the included Microsoft runtimes. They don't apply to sludgemu's GPL code.
3. Select **Add game**, choose a package folder or executable, then select **Play**. The app shows startup stages, releases its WebView when the title takes over and reopens the library when the session ends. You can override global settings for each game.

The release includes FidelityFX (FSR) and a self-contained account helper. If WebView2 is missing, the launcher offers Microsoft's installer. In **Settings**, you can choose to download DLSS from NVIDIA for a supported RTX GPU. **Accounts → Sign in with Microsoft → Connect Xbox** links a profile for local saves and achievements. Offline play needs neither sign-in nor DLSS. See [launcher setup](launcher/README.md#accounts) for what linking authorizes.

<p align="center">
  <img src="docs/images/launcher.png" width="800" alt="The sludgemu launcher showing a library of games and the Add game button">
</p>

**First run:** Shader compilation can cause hitches or skipped draws. sludgemu caches shaders between runs and may prepare them again after an emulator or driver update.

**Shortcuts:** `F11` or `Alt+Enter` toggles fullscreen. `Insert` toggles the performance overlay and `Home` opens [settings](docs/OVERLAY.md) independently. Change both shortcuts in launcher Settings.

For direct launches and scripts, use the independent CLI:

```powershell
.\sludgemu-cli.exe --console "C:\Games\Example"
```

## Building from source

- Visual Studio 2026 with **Desktop development with C++** and **C++ Clang Compiler for Windows**
- CMake 3.25+ and Ninja, or CMake 4.2+ for the Visual Studio 2026 generator
- Node.js 24 with npm, Rust targeting `x86_64-pc-windows-msvc`, and .NET SDK 10 or later for the launcher and account helper

Run from the repository root in a regular shell. The first build downloads dependencies.

```powershell
cmake --preset ninja-release
cmake --build --preset ninja-release
```

Open `build\ninja-release\bin\sludgemu.exe`. The default build places the desktop app alongside `sludgemu-cli.exe` and its private desktop session host, `sludgemu-runtime.exe`. No packaging step is needed to run from the build directory.

<details>
<summary>Visual Studio, debug and native-only builds</summary>

```powershell
cmake --preset vs2026
cmake --build --preset vs2026-release
```

The solution is `build\vs2026\sludgemu.slnx`. The executables are in `build\vs2026\bin\RelWithDebInfo\`.

- **Debug:** Use `ninja-debug` for both Ninja commands, or `vs2026-debug` for the Visual Studio build command.
- **Native only:** Configure with `-DSLUDGE_BUILD_LAUNCHER=OFF` to skip Node.js, Rust and .NET. Run `sludgemu-cli.exe` with a title path. This build cannot be packaged as a full release.
- **Linker threads:** Configure with `-DSLUDGE_LTO_JOBS=N` to limit parallel ThinLTO jobs.
- **Tests:** Configure with `-DSLUDGE_BUILD_TESTS=ON`, rebuild and run `ctest --preset ninja-release -V` for individual timings. Add `-DSLUDGE_RUNTIME_TESTS=ON` for hardware integration tests.
- **Developer tools:** Configure with `-DSLUDGE_BUILD_TOOLS=ON` for `shader_tool`. Neither tests nor tools are built by default.

</details>

## Documentation

- [Command-line options, logs and debugging](docs/USAGE.md)
- [Launcher, profiles and distribution packaging](launcher/README.md)
- [Performance overlay](docs/OVERLAY.md)
- [Architecture](docs/ARCHITECTURE.md) · [GPU memory](docs/GPU_MEMORY.md) · [BCPack texture decoding](docs/BCPACK.md)

## Contributing

**Bug reports:** Include the commit, reproduction steps, expected and actual behavior, Windows version, CPU, RAM, GPU, driver, and console model. Run with `--console --log-level=debug` and share only relevant, redacted excerpts from `sludgemu.log`.

**Pull requests:** Follow [`.clang-format`](.clang-format) for C++ changes, add focused tests and describe how you verified the change. For graphics changes, include a comparison you have permission to share.

The native runtime uses C++20, a static CRT, no exceptions or RTTI and `-fno-strict-aliasing`. Don't introduce implicit [TLS](docs/ARCHITECTURE.md#tls) (`thread_local` or thread-safe statics) in the native runtime or its entry points. Diagnostic code must not acquire the loader lock.

Do not post or link to title files, keys or GDK material. Crash dumps and graphics captures can contain private data or game assets. Don't upload them publicly.

## License

sludgemu is licensed under the [GNU GPL v3.0 or later](LICENSE). The XMA decoder is derived from [FFmpeg](https://ffmpeg.org/) (LGPL-2.1-or-later). See the [runtime](THIRD_PARTY.md) and [launcher](launcher/THIRD_PARTY_LAUNCHER.md) third-party notices.

Xbox, Xbox One, Xbox Series X|S, DirectX, and DirectStorage are trademarks of Microsoft Corporation. AMD and FidelityFX are trademarks of Advanced Micro Devices, Inc. sludgemu is not affiliated with or endorsed by Microsoft or AMD.
