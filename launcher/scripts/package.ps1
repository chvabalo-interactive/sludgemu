<#
.SYNOPSIS
  Assemble the built desktop, CLI and private runtime into a Windows release.
  No compiler, npm install or rebuild. The destination must be empty.
  -Zip also writes a sibling .zip file.
#>
[CmdletBinding()]
param(
    [string]$NativeDir,
    [string]$OutputDir,
    [switch]$Zip
)
$ErrorActionPreference = 'Stop'
$LauncherRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent $LauncherRoot
if (!$NativeDir) {
    $builds = @('ninja-release/bin', 'vs2026/bin/RelWithDebInfo') | ForEach-Object {
        $dir = Join-Path $RepoRoot "build/$_"
        if (Test-Path -LiteralPath "$dir/runtime-files.txt" -PathType Leaf) { $dir }
    }
    if (@($builds).Count -ne 1 -or !$builds) { throw 'Specify -NativeDir with exactly one built release (for example build/ninja-release/bin).' }
    $NativeDir = $builds
}
$NativeDir = (Resolve-Path -LiteralPath $NativeDir).Path
if (!$OutputDir) { $OutputDir = Join-Path $RepoRoot ('build/launcher-package-' + (Get-Date -Format yyyyMMdd-HHmmss)) }
$dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir).TrimEnd('\', '/')
if (!$dest -or $dest -match '^[A-Za-z]:$' -or $dest -in @($HOME, $RepoRoot, $NativeDir)) {
    throw "Refusing unsafe OutputDir: $dest"
}
if (Test-Path -LiteralPath $dest) {
    $item = Get-Item -LiteralPath $dest -Force
    if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $dest -Force | Select-Object -First 1)) {
        throw "OutputDir must be absent or an empty directory (not a link); nothing will be deleted: $dest"
    }
}
if ($Zip -and (Test-Path -LiteralPath "$dest.zip")) { throw "Refusing to overwrite $dest.zip" }

# CMake owns the native file list. Never glob a developer's bin or assets directory:
# it can also contain local GDK/NVIDIA DLLs, logs, saves and crash dumps.
$manifest = @(Get-Content -LiteralPath "$NativeDir/runtime-files.txt")
function Get-TextHash([string]$Text) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text))).Replace('-', '') }
    finally { $sha.Dispose() }
}
if ($manifest.Count -lt 3 -or $manifest[0] -ne 'sludgemu-cli.exe' -or
    $manifest[-1] -ne "# $(Get-TextHash ($manifest[0..($manifest.Count-2)] -join "`n"))") {
    throw 'Missing or incomplete runtime manifest. Rebuild sludgemu.'
}
if ($manifest -notcontains '# launcher') { throw 'Native-only build. Reconfigure with SLUDGE_BUILD_LAUNCHER=ON and rebuild.' }
if ($manifest[1] -ne 'sludgemu-runtime.exe') { throw 'Incomplete launcher runtime manifest. Rebuild sludgemu.' }
$files = foreach ($path in $manifest) {
    if ($path -in @($manifest[-1], '# launcher')) { continue }
    if ($path -notmatch '^(sludgemu-(cli|runtime)\.exe|LICENSE|THIRD_PARTY\.md|assets/(fonts|licenses)/[a-z0-9_.-]+\.(txt|ttf|md))$' -and
        $path -notmatch '^(dxcompiler|dxil|dstorage(core)?|D3D12/d3d12(core|sdklayers)|sludgemu_tls_donor_[0-8]|amd_fidelityfx_(loader|upscaler)_dx12|msvcp140|vcruntime140(_1)?)\.dll$') {
        throw "Unexpected runtime manifest entry: $path"
    }
    $path
}
$files += @('sludgemu.exe', 'account/sludgemu.account.exe', 'account/dotnet-LICENSE.txt',
            'account/dotnet-NOTICES.txt', 'account/desktop-LICENSE.txt')
foreach ($path in $files) {
    if (!(Test-Path -LiteralPath "$NativeDir/$path" -PathType Leaf) -or (Get-Item -LiteralPath "$NativeDir/$path").Length -eq 0) {
        throw "Missing or empty release file: $path. Build the full launcher-enabled release first."
    }
}
foreach ($path in $files) {
    $target = Join-Path $dest $path
    [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
    [IO.File]::Copy((Join-Path $NativeDir $path), $target)
}
$licenses = Join-Path $dest 'assets/licenses'
$terms = @('agility-LICENSE.txt', 'dstorage-LICENSE.txt', 'dxc-LICENSE-MS.txt') | ForEach-Object {
    [IO.File]::ReadAllText((Join-Path $licenses $_))
}
[IO.File]::WriteAllText("$dest/Microsoft-runtime-terms.txt", ($terms -join "`r`n`r`n"), [Text.UTF8Encoding]::new($false))
Copy-Item -LiteralPath "$LauncherRoot/THIRD_PARTY_LAUNCHER.md" -Destination $licenses
Copy-Item -LiteralPath "$PSScriptRoot/webview2-notices.txt" -Destination $licenses
& node "$PSScriptRoot/dependency-inventory.mjs" "$licenses/launcher-dependency-inventory.txt" $LauncherRoot
if ($LASTEXITCODE) { throw 'Launcher dependency inventory failed.' }

# Microsoft's Evergreen bootstrapper is redistributable. Fetch it only for ZIP/folder
# assembly; launcher startup never downloads anything without the player's consent.
$setup = Join-Path $dest 'MicrosoftEdgeWebview2Setup.exe'
& curl.exe --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --max-time 120 --output $setup 'https://go.microsoft.com/fwlink/p/?LinkId=2124703'
if ($LASTEXITCODE) { throw 'Could not download the WebView2 bootstrapper from Microsoft.' }
$signature = Get-AuthenticodeSignature -LiteralPath $setup
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '(^|, )CN=Microsoft Corporation(,|$)') {
    throw 'The WebView2 bootstrapper did not have a valid Microsoft signature. Do not distribute this folder.'
}
if ($Zip) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory($dest, "$dest.zip")
    Write-Host "ZIP ready: $dest.zip"
}
Write-Host "Package ready: $dest"
