# Guided local-only wrapper for import_toast_art.py. Run from any directory.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$importer = Join-Path $PSScriptRoot 'import_toast_art.py'
$header = 'src/gpu/private_toast_assets/packed_art.h'
$glyph = 'launcher/src/components/private-toast-assets/gamerscore.ts'

function Confirm-Choice([string]$Prompt) {
    return ((Read-Host "$Prompt [y/N]").Trim() -match '^(y|yes)$')
}

function Read-LocalFile([string]$Prompt, [string[]]$Extensions) {
    while ($true) {
        $answer = (Read-Host "$Prompt (Enter to cancel)").Trim()
        if (!$answer) { throw 'Cancelled; no artwork was imported.' }
        # Explorer's Copy as path includes quotes; never evaluate the input as code.
        if ($answer.Length -ge 2 -and (($answer[0] -eq '"' -and $answer[-1] -eq '"') -or
                ($answer[0] -eq "'" -and $answer[-1] -eq "'"))) {
            $answer = $answer.Substring(1, $answer.Length - 2)
        }
        try {
            $item = Get-Item -LiteralPath $answer -Force
            if ($item -isnot [System.IO.FileInfo] -or
                ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -or
                $item.Extension -notin $Extensions) {
                throw "Choose a regular $($Extensions -join ' or ') file."
            }
            return $item.FullName
        } catch { Write-Warning $_.Exception.Message }
    }
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$(Split-Path -Leaf $Executable) failed (exit $LASTEXITCODE)." }
}

function Find-Python {
    # Prefer an installed interpreter; avoid automatic Microsoft Store aliases.
    $candidates = @()
    foreach ($name in @('python.exe', 'py.exe')) {
        $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command -and $command.Source -notlike '*\Microsoft\WindowsApps\*') {
            $candidates += $command.Source
        }
    }
    while ($true) {
        if (!$candidates.Count) {
            Write-Host 'Python 3.10+ is required. Install it if needed, then select python.exe.'
            $candidates = @(Read-LocalFile 'Python interpreter' @('.exe'))
        }
        foreach ($path in $candidates) {
            $prefix = @()
            if ((Split-Path -Leaf $path) -ieq 'py.exe') { $prefix = @('-3') }
            try {
                & $path @prefix -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' *> $null
                if ($LASTEXITCODE -eq 0) {
                    return [pscustomobject]@{ Path = $path; Prefix = $prefix }
                }
            } catch { }
        }
        $candidates = @()
        Write-Warning 'No usable Python 3.10+ interpreter was found.'
    }
}

function Find-Inkscape {
    $command = Get-Command inkscape.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { return $command.Source }
    if ($env:ProgramFiles) {
        $standard = Join-Path $env:ProgramFiles 'Inkscape/bin/inkscape.exe'
        if (Test-Path -LiteralPath $standard -PathType Leaf) { return $standard }
    }
    Write-Host 'SVG input needs installed Inkscape. Install it if needed, or use PNG trophy images instead.'
    return (Read-LocalFile 'Inkscape executable' @('.exe'))
}

if (!(Test-Path -LiteralPath $importer -PathType Leaf)) { throw 'Run this script from a SludgeMu source checkout.' }
Write-Host 'SludgeMu local achievement artwork wizard'
Write-Host 'Use artwork you own or are authorized to use. Inputs and generated artwork stay local.'
Write-Host 'The project logo is fixed. The built-in Gamerscore glyph is retained unless you import a G icon separately.'

# Verify generated paths are untracked AND ignored before creating any payload.
$git = $null
if (Test-Path -LiteralPath (Join-Path $repo '.git')) {
    $git = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$git) { throw 'Git is required to verify the generated paths in this checkout.' }
    foreach ($relative in @($header, $glyph)) {
        $tracked = @(& $git.Source -C $repo ls-files -- $relative)
        if ($LASTEXITCODE -ne 0 -or $tracked.Count) { throw "Refusing to overwrite tracked or unverifiable artwork: $relative" }
        & $git.Source -C $repo check-ignore -q -- $relative
        if ($LASTEXITCODE -ne 0) { throw "Generated artwork must be Git-ignored: $relative" }
    }
}

$full = Read-LocalFile 'Full trophy artwork (SVG or PNG)' @('.svg', '.png')
$cup = Read-LocalFile 'Handleless trophy artwork (SVG or PNG)' @('.svg', '.png')
$sheet = Read-LocalFile 'Rare sprite strip (147 frames, 11025x75 or 22050x150 PNG)' @('.png')
$python = Find-Python
try {
    $prefix = @($python.Prefix)
    & $python.Path @prefix -c 'import PIL' *> $null
    $pillowReady = ($LASTEXITCODE -eq 0)
} catch { $pillowReady = $false }
if (!$pillowReady) {
    throw ('Pillow is required. Run: & "{0}" {1} -m pip install Pillow; then rerun the wizard.' -f $python.Path, ($python.Prefix -join ' '))
}
$inkscape = 'inkscape'
if ([IO.Path]::GetExtension($full) -ieq '.svg' -or [IO.Path]::GetExtension($cup) -ieq '.svg') {
    $inkscape = Find-Inkscape
}

$replace = (Test-Path -LiteralPath (Join-Path $repo $header)) -or (Test-Path -LiteralPath (Join-Path $repo $glyph))
if ($replace) {
    Write-Host 'An existing local artwork payload was found. Replacing it resets any imported custom G icon to the built-in G.'
    if (!(Confirm-Choice "Replace the importer's own prior generated files")) { Write-Host 'Cancelled; existing artwork was kept.'; return }
}

$stage = Join-Path ([IO.Path]::GetTempPath()) ('sludgemu-toast-' + [Guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($stage) | Out-Null
$staged = @()
try {
    $sources = @($full, $cup, $sheet)
    $stems = @('trophy_full', 'trophy_no_handles', 'spritesheet')
    for ($i = 0; $i -lt $sources.Count; ++$i) {
        $extension = [IO.Path]::GetExtension($sources[$i]).ToLowerInvariant()
        $limit = if ($extension -eq '.svg') { 1MB } else { 16MB }
        if ((Get-Item -LiteralPath $sources[$i]).Length -gt $limit) { throw 'Artwork file exceeds the importer size limit.' }
        $destination = Join-Path $stage ($stems[$i] + $extension)
        $staged += $destination
        Copy-Item -LiteralPath $sources[$i] -Destination $destination
    }
    $arguments = @($python.Prefix) + @($importer, $stage, '--inkscape', $inkscape)
    if ($replace) { $arguments += '--replace' }
    Invoke-Checked $python.Path $arguments
} finally {
    # Delete only the three known temporary copies, then the empty unique directory.
    foreach ($copy in $staged) { if (Test-Path -LiteralPath $copy) { Remove-Item -LiteralPath $copy -Force } }
    [IO.Directory]::Delete($stage, $false)
}
Write-Host "Generated: $(Join-Path $repo $header)"
Write-Host 'The existing executable is unchanged until rebuilt.'

if (Confirm-Choice 'Configure and build ninja-release now (first build may download normal build dependencies)') {
    $cmake = Get-Command cmake.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$cmake) { throw 'CMake is required for the build. Artwork is imported; open Developer PowerShell or add CMake to PATH, then use the README.md build steps.' }
    $test = Confirm-Choice 'Also enable and run unit tests (no runtime/hardware integration tests)'
    $configure = @('--preset', 'ninja-release')
    if ($test) { $configure += @('-DSLUDGE_BUILD_TESTS=ON', '-DSLUDGE_RUNTIME_TESTS=OFF') }
    Push-Location -LiteralPath $repo
    try {
        Invoke-Checked $cmake.Source $configure
        Invoke-Checked $cmake.Source @('--build', '--preset', 'ninja-release')
        if ($test) {
            $ctest = Get-Command ctest.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1
            Invoke-Checked $ctest.Source @('--preset', 'ninja-release', '--output-on-failure', '--no-tests=error')
        }
        Write-Host "Build output: $(Join-Path $repo 'build/ninja-release/bin')"
        Write-Host 'Open the rebuilt SludgeMu launcher or CLI to visually test the toast.'
    } finally { Pop-Location }
} else {
    Write-Host 'Build later from the repository root: cmake --preset ninja-release; cmake --build --preset ninja-release'
}
if ($git) { Invoke-Checked $git.Source @('-C', $repo, 'status', '--short') }
Write-Host 'Local artwork is deliberately Git-ignored. Nothing was staged, committed or pushed.'
Write-Host 'Only rights-cleared artwork can be integrated separately for a public build; review source and license notices first.'
