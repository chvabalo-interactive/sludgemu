# Third-party notices for the shipped launcher

See `launcher-dependency-inventory.txt` for the Windows x64 build's
locked npm packages and resolved Rust crates, including build tools.
`launcher-dependency-notices.txt` contains their license terms and
notices as supplied with those versions. Some entries are used only
during the build, or are optional npm packages for other platforms.
Exact sources for the Cargo registry crates, including crates under the
Mozilla Public License, are linked in the inventory.

## UI components (shadcn/ui)

The launcher's button, input, select, switch, and dialog components
are based on the [shadcn/ui New York registry](https://ui.shadcn.com/).

> MIT License
>
> Copyright (c) 2023 shadcn
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Fonts

Inter is licensed under the SIL Open Font License 1.1; see
`assets/fonts/LICENSE.txt` in the package. The launcher UI embeds WOFF2
instances (weights 400/500/600) generated from the official Inter
variable font. The package also contains the native overlay's Inter TTF files.

## App icon and logo

The application icon set (16/32/64/128 px) and the titlebar logo are the
project-supplied sludgemu16.png / sludgemu32.png / sludgemu64.png /
sludgemu128.png files kept in the shared `assets/icons/` directory at
the repository root (the titlebar logo is the supplied 128 px PNG).
The launcher build references them in place; `src-tauri/icons/icon.ico`
is generated from the supplied 16 and 32 px PNGs.

## Windows runtime components

- See `LICENSE` and `THIRD_PARTY.md` at the package root for SludgeMu,
  the native runtime, and how to obtain the corresponding source.
- The self-contained Microsoft and Xbox account helper embeds Microsoft
  .NET and Windows Desktop runtime components. The licenses and
  third-party notices for the runtime packs used in the build are
  `account/dotnet-LICENSE.txt`, `account/dotnet-NOTICES.txt`, and
  `account/desktop-LICENSE.txt`.
- The launcher uses Microsoft's WebView2 loader (see `webview2-notices.txt`
  for the license and notices from Microsoft.Web.WebView2 1.0.3800.47)
  and the Windows Evergreen WebView2 Runtime. The package includes Microsoft's
  Evergreen bootstrapper for systems that lack the runtime, not the
  full runtime itself. See
  [Microsoft's WebView2 distribution documentation](https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/distribution).
- Streamline and DLSS DLLs are not included. The optional installer
  downloads them directly from NVIDIA; the separate NVIDIA terms
  apply.
