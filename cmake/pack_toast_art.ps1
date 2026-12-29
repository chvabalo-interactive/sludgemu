param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Out
)
# Rasterize the bundled trophy SVGs and pack the rare badge strip into the
# native toast atlas format. The build needs no external image tools.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.IO;
using System.Text;

public static class ToastArtPacker {
    public static byte[] Icon(byte[] rgba) {
        byte[] mask = new byte[98 * 98];
        for (int y = 0; y < 96; y++)
            for (int x = 0; x < 96; x++)
                mask[(y + 1) * 98 + x + 1] = rgba[(y * 96 + x) * 4 + 3];
        return mask;
    }

    public static byte[] Sheet(string path) {
        const int frames = 147, size = 75, stride = 77, columns = 12;
        const int width = columns * stride, height = 13 * stride;
        byte[] atlas = new byte[width * height * 3];
        for (int i = 0; i < atlas.Length; i += 3) {
            atlas[i] = 66; atlas[i + 1] = 175; atlas[i + 2] = 13;
        }
        using (Bitmap source = new Bitmap(path)) {
            int scale = source.Height / size;
            if ((scale != 1 && scale != 2) || source.Height != size * scale ||
                source.Width != frames * source.Height)
                throw new InvalidDataException("Expected 147 square frames at 75 or 150 pixels.");
            byte[] frame = new byte[size * size * 3];
            for (int i = 0; i < frames; i++) {
                for (int y = 0; y < size; y++) {
                    for (int x = 0; x < size; x++) {
                        int r = 0, g = 0, b = 0;
                        for (int dy = 0; dy < scale; dy++) {
                            for (int dx = 0; dx < scale; dx++) {
                                Color pixel = source.GetPixel(i * source.Height + x * scale + dx, y * scale + dy);
                                if (pixel.A != 255) throw new InvalidDataException("Rare badge frames must be opaque.");
                                r += pixel.R; g += pixel.G; b += pixel.B;
                            }
                        }
                        int offset = (y * size + x) * 3, n = scale * scale;
                        frame[offset] = (byte)((r + n / 2) / n);
                        frame[offset + 1] = (byte)((g + n / 2) / n);
                        frame[offset + 2] = (byte)((b + n / 2) / n);
                    }
                }
                for (int y = 0; y < stride; y++) {
                    for (int x = 0; x < stride; x++) {
                        int sx = Math.Max(0, Math.Min(size - 1, x - 1));
                        int sy = Math.Max(0, Math.Min(size - 1, y - 1));
                        int dest = ((i / columns * stride + y) * width + i % columns * stride + x) * 3;
                        Buffer.BlockCopy(frame, (sy * size + sx) * 3, atlas, dest, 3);
                    }
                }
            }
        }
        return atlas;
    }

    private static bool Equal(byte[] pixels, int a, int b, int channels) {
        for (int c = 0; c < channels; c++)
            if (pixels[a * channels + c] != pixels[b * channels + c]) return false;
        return true;
    }

    public static void Append(StringBuilder text, string name, byte[] raw, int channels) {
        using (MemoryStream packed = new MemoryStream()) {
            int count = raw.Length / channels;
            for (int i = 0; i < count;) {
                int repeat = 1;
                while (repeat < 128 && i + repeat < count && Equal(raw, i, i + repeat, channels)) repeat++;
                if (repeat >= 2) {
                    packed.WriteByte((byte)(0x80 | (repeat - 1)));
                    packed.Write(raw, i * channels, channels);
                    i += repeat;
                } else {
                    int end = i + 1;
                    while (end < count && end - i < 128 &&
                           (end + 1 == count || !Equal(raw, end, end + 1, channels))) end++;
                    packed.WriteByte((byte)(end - i - 1));
                    packed.Write(raw, i * channels, (end - i) * channels);
                    i = end;
                }
            }
            text.AppendLine("inline constexpr u8 " + name + "[] = {");
            byte[] bytes = packed.ToArray();
            for (int i = 0; i < bytes.Length; i++) {
                if (i % 24 == 0) text.Append("    ");
                text.Append("0x").Append(bytes[i].ToString("x2")).Append(",");
                text.Append(i % 24 == 23 || i + 1 == bytes.Length ? "\n" : " ");
            }
            text.AppendLine("};");
        }
    }
}
'@

function Brush($value) {
    if ($value -eq 'none') { return $null }
    return [Windows.Media.SolidColorBrush]::new([Windows.Media.ColorConverter]::ConvertFromString($value))
}
function Draw-Node($node, $context, $fill, $stroke, $width, $cap) {
    if ($node.HasAttribute('fill')) { $fill = $node.GetAttribute('fill') }
    if ($node.HasAttribute('stroke')) { $stroke = $node.GetAttribute('stroke') }
    if ($node.HasAttribute('stroke-width')) { $width = [double]$node.GetAttribute('stroke-width') }
    if ($node.HasAttribute('stroke-linecap')) { $cap = $node.GetAttribute('stroke-linecap') }
    $transformed = $false
    if ($node.HasAttribute('transform')) {
        $group = [Windows.Media.TransformGroup]::new()
        $parts = [regex]::Matches($node.GetAttribute('transform'), '(translate|scale)\(([^)]+)\)')
        for ($i = $parts.Count - 1; $i -ge 0; $i--) {
            $part = $parts[$i]
            $xy = $part.Groups[2].Value -split '[,\s]+' | ForEach-Object { [double]$_ }
            if ($part.Groups[1].Value -eq 'translate') { $group.Children.Add([Windows.Media.TranslateTransform]::new($xy[0], $xy[1])) }
            else { $group.Children.Add([Windows.Media.ScaleTransform]::new($xy[0], $xy[1])) }
        }
        $context.PushTransform($group)
        $transformed = $true
    }
    $pen = $null
    if ($stroke -ne 'none') {
        $pen = [Windows.Media.Pen]::new((Brush $stroke), $width)
        if ($cap -eq 'square') { $pen.StartLineCap = 'Square'; $pen.EndLineCap = 'Square' }
    }
    switch ($node.LocalName) {
        'svg' { foreach ($child in $node.ChildNodes) { if ($child -is [System.Xml.XmlElement]) { Draw-Node $child $context $fill $stroke $width $cap } } }
        'g' { foreach ($child in $node.ChildNodes) { if ($child -is [System.Xml.XmlElement]) { Draw-Node $child $context $fill $stroke $width $cap } } }
        'path' { $context.DrawGeometry((Brush $fill), $pen, [Windows.Media.Geometry]::Parse($node.GetAttribute('d'))) }
        'rect' {
            $rect = [Windows.Rect]::new([double]$node.GetAttribute('x'), [double]$node.GetAttribute('y'), [double]$node.GetAttribute('width'), [double]$node.GetAttribute('height'))
            $rx = [double]$node.GetAttribute('rx')
            $context.DrawRoundedRectangle((Brush $fill), $pen, $rect, $rx, $rx)
        }
        default { throw "Unexpected SVG element $($node.LocalName)" }
    }
    if ($transformed) { $context.Pop() }
}
function Render-Icon($name) {
    [xml]$doc = Get-Content -Raw -LiteralPath (Join-Path $Source "$name.svg")
    $visual = [Windows.Media.DrawingVisual]::new()
    $context = $visual.RenderOpen()
    $context.PushTransform([Windows.Media.ScaleTransform]::new(96.0 / 493, 96.0 / 493))
    Draw-Node $doc.DocumentElement $context '#000000' 'none' 1 'flat'
    $context.Pop()
    $context.Close()
    $bitmap = [Windows.Media.Imaging.RenderTargetBitmap]::new(96, 96, 96, 96, [Windows.Media.PixelFormats]::Pbgra32)
    $bitmap.Render($visual)
    $pixels = New-Object byte[] (96 * 96 * 4)
    $bitmap.CopyPixels($pixels, 96 * 4, 0)
    return ,([ToastArtPacker]::Icon($pixels))
}

$header = [System.Text.StringBuilder]::new()
[void]$header.AppendLine('// Generated by cmake/pack_toast_art.ps1. Do not edit.')
[void]$header.AppendLine('#pragma once')
[void]$header.AppendLine('#include <array>')
[void]$header.AppendLine('#include "gpu/achievement_toast_asset.h"')
[void]$header.AppendLine('namespace default_toast_assets {')
[ToastArtPacker]::Append($header, 'trophy_full', (Render-Icon 'fulltrophynew'), 1)
[ToastArtPacker]::Append($header, 'trophy_cup', (Render-Icon 'nohandletrophynew'), 1)
[ToastArtPacker]::Append($header, 'rare_sheet', [ToastArtPacker]::Sheet((Join-Path $Source 'newpritenew.png')), 3)
[void]$header.AppendLine('inline constexpr std::array<achievement_banner::PackedImage, 5> images{{')
[void]$header.AppendLine('    {0, 0, 1, {}}, {0, 0, 1, {}},')
[void]$header.AppendLine('    {98, 98, 1, trophy_full}, {98, 98, 1, trophy_cup},')
[void]$header.AppendLine('    {924, 1001, 3, rare_sheet},')
[void]$header.AppendLine('}};')
[void]$header.AppendLine('} // namespace default_toast_assets')
$directory = Split-Path $Out -Parent
if ($directory) { New-Item -ItemType Directory -Force $directory | Out-Null }
$text = $header.ToString()
if (!(Test-Path $Out) -or [IO.File]::ReadAllText($Out) -ne $text) {
    [IO.File]::WriteAllText($Out, $text)
}
