# Embedded in the launcher. Download and unpack data only; never execute archive contents.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

function Receive-Archive($destination, [long] $expectedBytes) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $url = [Uri] $env:SLUDGE_DLSS_URL
    $timer = [Diagnostics.Stopwatch]::StartNew()
    for ($hop = 0; $hop -lt 5; $hop++) {
        if ($url.Scheme -cne 'https' -or -not $url.IsDefaultPort -or $url.UserInfo -or
            $url.Host -notin @('github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com')) {
            throw 'The SDK download was redirected to an unexpected address.'
        }
        $request = [Net.WebRequest]::CreateHttp($url)
        $request.AllowAutoRedirect = $false
        $request.Timeout = 30000
        $request.ReadWriteTimeout = 30000
        $request.UserAgent = 'sludgemu-launcher'
        try {
            $response = $request.GetResponse()
        } catch {
            # Do not expose signed CDN URLs from exceptions to the launcher.
            throw 'Could not download from the official NVIDIA SDK release. Check your connection and retry.'
        }
        try {
            $code = [int] $response.StatusCode
            if ($code -in @(301, 302, 303, 307, 308)) {
                $location = $response.Headers['Location']
                if (-not $location) { throw 'The SDK download redirect did not specify an address.' }
                $url = [Uri]::new($url, $location)
                continue
            }
            if ($code -ne 200) { throw "Could not download the NVIDIA SDK (HTTP $code)." }
            if ($response.ContentLength -ge 0 -and $response.ContentLength -ne $expectedBytes) {
                throw 'The NVIDIA SDK download has an unexpected size.'
            }
            $source = $response.GetResponseStream()
            try {
                $buffer = [byte[]]::new(65536)
                $total = 0L
                while ($true) {
                    if ($timer.Elapsed.TotalMinutes -ge 10) { throw 'The NVIDIA SDK download timed out.' }
                    try { $count = $source.Read($buffer, 0, $buffer.Length) }
                    catch { throw 'The NVIDIA SDK download was interrupted. Check your connection and retry.' }
                    if ($count -eq 0) { break }
                    $total += $count
                    if ($total -gt $expectedBytes) { throw 'The NVIDIA SDK download exceeds its expected size.' }
                    $destination.Write($buffer, 0, $count)
                }
                if ($total -ne $expectedBytes) { throw 'The NVIDIA SDK download was incomplete.' }
            } finally { $source.Dispose() }
            return
        } finally { $response.Dispose() }
    }
    throw 'The NVIDIA SDK download exceeded the redirect limit.'
}

try {
    $stage = $env:SLUDGE_DLSS_STAGE
    $zipPath = [IO.Path]::Combine($stage, 'sdk.zip')
    $zip = [IO.FileStream]::new($zipPath, 'CreateNew', 'ReadWrite', 'None', 65536, 'DeleteOnClose')
    try {
        Receive-Archive $zip ([long] $env:SLUDGE_DLSS_ARCHIVE_BYTES)
        $zip.Position = 0
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $actual = [BitConverter]::ToString($sha.ComputeHash($zip)).Replace('-', '') }
        finally { $sha.Dispose() }
        if ($actual -ne $env:SLUDGE_DLSS_ARCHIVE_HASH) {
            throw 'The NVIDIA SDK failed its SHA-256 integrity check. No DLLs were installed.'
        }

        $zip.Position = 0
        $null = [Reflection.Assembly]::Load('System.IO.Compression, Version=4.0.0.0, Culture=neutral, PublicKeyToken=b77a5c561934e089')
        $archive = [IO.Compression.ZipArchive]::new($zip, 'Read', $true)
        try {
            foreach ($item in $env:SLUDGE_DLSS_MANIFEST.Split(';')) {
                $entryName, $fileName, $bytes = $item.Split('|')
                $entry = $archive.GetEntry($entryName)
                if ($null -eq $entry -or $entry.Length -ne [long] $bytes) {
                    throw "The NVIDIA SDK is missing the expected file: $entryName."
                }
                $source = $entry.Open()
                try {
                    $dest = [IO.File]::Open([IO.Path]::Combine($stage, $fileName), 'CreateNew', 'Write', 'None')
                    try {
                        $source.CopyTo($dest)
                        $dest.Flush($true)
                    } finally { $dest.Dispose() }
                } finally { $source.Dispose() }
            }
        } finally { $archive.Dispose() }
    } finally { $zip.Dispose() }
} catch {
    [Console]::WriteLine("DLSS setup failed: $($_.Exception.Message)")
    exit 1
}
