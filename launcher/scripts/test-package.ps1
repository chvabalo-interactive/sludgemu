# Smoke the release ZIP, not the build tree. No game, account or desktop is required.
param([Parameter(Mandatory)][string]$Zip)
$ErrorActionPreference = 'Stop'
$root = Join-Path ([IO.Path]::GetTempPath()) ('sludgemu smoke ' + [guid]::NewGuid())
$bin = Join-Path $root 'extracted'
$oldLocal = $env:LOCALAPPDATA
$oldAuth = $env:SLUDGE_XBL_AUTHORIZATION
try {
    Expand-Archive -LiteralPath $Zip -DestinationPath $bin
    $env:LOCALAPPDATA = [IO.Directory]::CreateDirectory("$root/local").FullName
    $env:SLUDGE_XBL_AUTHORIZATION = $null
    $unsafe = Get-ChildItem -LiteralPath $bin -Recurse -File | Where-Object {
        $_.Name -match '^(sl\..*|nvngx.*|sludgemu_account)\.dll$|^sludgemu-launcher\.exe$|\.(pdb|log|dmp|wpix|etl|pem|key|pfx)$'
    }
    if ($unsafe) { throw "Unexpected release files: $unsafe" }
    foreach ($file in @('sludgemu.exe', 'sludgemu-cli.exe', 'sludgemu-runtime.exe',
        'MicrosoftEdgeWebview2Setup.exe', 'D3D12/D3D12Core.dll',
        'amd_fidelityfx_upscaler_dx12.dll', 'assets/fonts/Inter-Regular.ttf', 'assets/licenses/launcher-dependency-inventory.txt',
        'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'amd_fidelityfx_loader_dx12.dll',
        'assets/licenses/launcher-dependency-notices.txt', 'assets/licenses/webview2-notices.txt',
        'Microsoft-runtime-terms.txt', 'LICENSE')) {
        if (!(Test-Path -LiteralPath "$bin/$file" -PathType Leaf)) { throw "Missing ZIP entry: $file" }
    }
    foreach ($hostExe in @('sludgemu-cli.exe', 'sludgemu-runtime.exe')) {
        $response = & "$bin/$hostExe" --launcher-achievements 12345678 | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $response.source -ne 'offline' -or $null -eq $response.items) {
            throw "$hostExe failed the offline achievement query."
        }
    }
    # Invalid arguments exit before session access. A missing .NET host cannot produce this exit code.
    $broker = [Diagnostics.Process]::Start("$bin/account/sludgemu.account.exe", '--invalid')
    try {
        if (!$broker.WaitForExit(30000)) {
            $broker.Kill()
            $broker.WaitForExit()
            throw 'Packaged account helper timed out.'
        }
        if ($broker.ExitCode -ne 2) { throw "Packaged account helper returned $($broker.ExitCode), expected 2." }
    } finally { $broker.Dispose() }
    Write-Host 'ZIP passed: offline CLI and runtime queries, account entry point, runtime assets and exclusions.'
} finally {
    $env:LOCALAPPDATA = $oldLocal
    $env:SLUDGE_XBL_AUTHORIZATION = $oldAuth
    if (Test-Path -LiteralPath $root) { Remove-Item -Recurse -Force -LiteralPath $root }
}
