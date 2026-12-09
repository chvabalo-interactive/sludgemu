<div align="center">

<img src="docs/images/logo.png" alt="sludgemu" width="200">

### Xbox Series X|S compatibility layer for Windows

Runs console x64 binaries natively on Windows by reimplementing the console platform APIs around them — no CPU emulation involved.

![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-0078D4?style=flat-square&logo=windows&logoColor=white)
![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![Graphics](https://img.shields.io/badge/D3D12-Agility%20SDK-107C10?style=flat-square&logo=xbox&logoColor=white)
![Status](https://img.shields.io/badge/status-early%20development-FF6B00?style=flat-square)

</div>

> [!WARNING]
> **Early development.** No titles are currently playable. Expect startup failures, hangs, crashes, and missing features. No compatibility list is maintained yet.

> [!IMPORTANT]
> This repository contains **no Microsoft GDK code/headers** and **no game files**. You must provide your own legally obtained, decrypted title packages. Issues or PRs containing or linking to copyrighted material or GDK assets will be closed immediately.

---

## Building

### Prerequisites

- **OS:** Windows 10 or 11 (x64)
- **Toolchain:** Visual Studio 2026 (v18) with *Desktop development with C++* and *C++ Clang Compiler for Windows* (`clang-cl` / `lld-link`)
- **Build Tools:** CMake 3.25+ and Ninja *(CMake 4.2+ if using the VS 2026 IDE preset)*
- **Internet Access:** Needed on first configure to fetch dependencies (Agility SDK, DirectStorage, DXC, FidelityFX, Streamline SDK headers, libdeflate, Opus, addrlib)

### Build & Test

Run from any standard shell (no developer prompt required):

```powershell
# Configure and build (use ninja-debug for debug builds)
cmake --preset ninja-release
cmake --build --preset ninja-release

# Run tests
ctest --preset ninja-release
```

Binaries are written to `build/ninja-<config>/bin/`. Keep the copied runtime DLLs (`dstorage*.dll`, `dxcompiler.dll`, `dxil.dll`, `amd_fidelityfx_*.dll`, and `D3D12\D3D12Core.dll`) alongside `sludgemu.exe` if relocating the build.

> **Tip:** Pass `-DSLUDGE_LTO_JOBS=N` to limit ThinLTO link threads, or run `cmake --preset vs2026` to generate a Visual Studio solution (`build/vs2026/sludgemu.slnx`).

## Usage

```powershell
sludgemu.exe [options] <package directory | title exe> [-- title arguments]
```

- **Fullscreen:** `F11` or `Alt+Enter`
- **Console Model:** Defaults to **Series X** on systems with at least **24 GB RAM and 10 GB VRAM**, and **Series S** otherwise. Override with `--model=series-x` or `--model=series-s`.
- **First Run:** Shaders are translated and compiled on first use, which may cause hitches or skipped draws. Compiled shaders are cached for subsequent runs.
- **After a Driver or sludgemu Update:** Before the title starts, compute pipelines recorded in earlier runs are compiled again in helper processes, so the driver's shader cache is filled before the title waits on it (a "preparing shaders" window shows the progress). After a sludgemu update, the shaders those pipelines use are first translated again from the title's shader code kept in the shader cache ("translating shaders"). Skip with `--no-warm-pipelines`.

### Common Options

| Option | Description |
|---|---|
| `--model=series-x\|series-s` | Force the emulated console profile |
| `--console` | Open a live log console window |
| `--log-level=LEVEL` | `trace`, `debug`, `info` (default), `warn`, or `error` |
| `--frame-stats` | Log frame rate and worst frame time every second |
| `--gpu-debug` | Enable the D3D12 debug layer |
| `--gpu-warp` | Run on the WARP software rasterizer |
| `--upscaler=auto\|fsr\|dlss` | Select an upscaler preference. With `dlss` on an NVIDIA GPU the Streamline session stays up and the title's upscale calls are recorded as DLSS evaluations when DLSS can take their inputs; any other call, and any DLSS failure, uses FidelityFX. DLSS on the title's own frames is not yet verified |
| `--no-warm-pipelines` | Start the title without preparing recorded compute pipelines first |

The Streamline probe requires NVIDIA's signed production runtime DLLs next to `sludgemu.exe`; the build does
not redistribute them. See [third-party notices](THIRD_PARTY.md) for the release and license details.

At `--log-level=trace`, up to eight FidelityFX dispatch recordings include their supplied resource descriptions
and temporal scalars. These are command-list recording events, not proof of GPU execution or presented frames.

### Output Paths

- **Logs & Crash Dumps:** `sludgemu.log` and `sludgemu_crash.dmp` (alongside `sludgemu.exe`)
- **Saves & Shader Cache:** `%LOCALAPPDATA%\sludgemu\<title id>\`

<details>
<summary><b>Advanced Debugging & Environment Variables</b></summary>

#### Debugging Flags
- `--gpu-serialize` — Wait for the GPU after every submission
- `--break-on-stub` — Break into debugger on unimplemented imports
- `--dump-threads-after=N` — Log all thread backtraces every `N` seconds
- `--watch-write=SPEC` — Hardware watchpoint on an 8-byte address (`module.dll+0xRVA`, `0xADDRESS`, or `ldrentry:N`)
- `--trace-exec=SPEC[,...]` — Log registers on execution of up to 3 addresses

#### Environment Variables
- `SLUDGE_SHADER_DUMP=<dir>` — Dump raw shaders, inputs, and translated HLSL (inspect offline with `shader_tool`)
- `SLUDGE_SHADER_CACHE=0` — Disable the persistent shader disk cache
- `SLUDGE_TARGET_TILES=0` — Disable shared tile backing for render targets/UAVs
- `SLUDGE_CAPTURE_FRAMES=<first>[,<count>]` / `SLUDGE_CAPTURE_DIR=<dir>` — Save presented frames
- `SLUDGE_RENDERDOC_FRAME=<n>[,<n>...]` — Capture specific frames under RenderDoc or PIX (`F12` captures the next frame; PIX writes `sludgemu_frame<n>.wpix` next to `sludgemu.exe`)
- `SLUDGE_TRACE_TEXTURES=<W>x<H>` / `SLUDGE_TRACE_TEXTURES_DUMP=<dir>` — Trace/dump textures of a given size
- `SLUDGE_TRACE_SKIP=N` / `SLUDGE_TRACE_DUMP=BYTES` — Modifiers for `--trace-exec`

</details>

## Documentation

Deep-dive technical notes live in `docs/`:

- [Architecture](docs/ARCHITECTURE.md) — Loader, TLS, CPU topology, memory model, graphics, VFS, and Game Runtime
- [GPU Memory](docs/GPU_MEMORY.md) — Windows, page tables, coherence, textures, and shared render target tiles
- [BCPack](docs/BCPACK.md) — Stream format, rANS decoding, and BC1–BC7 reconstruction

## Contributing

Bug reports and pull requests are welcome.

### Reporting Issues
1. Reproduce with `--console --log-level=debug` and attach `sludgemu.log` (and `sludgemu_crash.dmp` on crashes).
2. Include your CPU, GPU + driver version, RAM, Windows version, and detected console model.
3. Never include or link to title files, keys, or GDK material.

### Submitting PRs
- Format all code using the repository's [`.clang-format`](.clang-format) and add tests in `tests/` where applicable.
- Keep in mind the core build constraints: C++20 without exceptions/RTTI (`/EHs-c- /GR-`), `-fno-strict-aliasing`, static CRT, **no implicit TLS** (`thread_local` / thread-safe statics) in `sludgemu.exe` (see [TLS notes](docs/ARCHITECTURE.md#tls)), and no loader-lock acquisition in diagnostic paths.
- Include RenderDoc captures or before/after screenshots for graphics changes.

## Third-Party & Legal

sludgemu is free software, licensed under the [GNU General Public License v3.0 or later](LICENSE).

Parts of sludgemu are ported from [larp](https://github.com/gamingwithhomie/larp) and the
[VIctory](https://github.com/Marvisak/VIctory) layer it is based on (both GPL-3.0-or-later): game save
storage (`src/hle/xgameruntime/game_save_store.cpp`) keeps their on-disk layout, so saves move between the
layers unchanged. Thanks to their authors.

The XMA decoder is derived from [FFmpeg](https://ffmpeg.org/) (**LGPL-2.1-or-later**). Build-time dependencies retain their respective licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).

<div align="center">
<sub>
Xbox, Xbox Series X|S, DirectX, and DirectStorage are trademarks of Microsoft Corporation. AMD and FidelityFX are trademarks of Advanced Micro Devices, Inc.<br>
sludgemu is not affiliated with or endorsed by Microsoft or AMD.
</sub>
</div>
