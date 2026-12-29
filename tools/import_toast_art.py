#!/usr/bin/env python3
"""Offline optional toast-art packer. Inputs and generated payload stay local.

No artwork, sound, credentials, or network download is part of this tool.
"""
from __future__ import annotations

import argparse
import json
from io import BytesIO
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

try:
    from PIL import Image
except ImportError:
    Image = None

SVG = "http://www.w3.org/2000/svg"
MARKER = "// Generated locally by tools/import_toast_art.py. Do not distribute without permission."
ART_HEADER = Path("src/gpu/private_toast_assets/packed_art.h")
LAUNCHER_GLYPH = Path("launcher/src/components/private-toast-assets/gamerscore.ts")
# Keep the historical second slot empty: the native logo is always SludgeMu's
# own project logo and cannot be replaced by an imported Xbox mark.
ICONS = (("gamerscore", "G"), ("reserved_logo", None), ("trophy_full", "trophy_full"),
         ("trophy_cup", "trophy_no_handles"))
SVG_TAGS = {"svg", "g", "path", "rect", "circle", "ellipse", "line", "polygon", "polyline"}
SVG_ATTRIBUTES = {
    "version", "viewBox", "width", "height", "x", "y", "d", "points", "cx", "cy",
    "r", "rx", "ry", "x1", "x2", "y1", "y2", "transform", "fill", "stroke",
    "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit",
    "fill-rule", "opacity", "fill-opacity", "stroke-opacity", "preserveAspectRatio",
}
FRAMES, FRAME_SIZE, STRIDE, COLUMNS = 147, 75, 77, 12
ROWS = (FRAMES + COLUMNS - 1) // COLUMNS

ET.register_namespace("", SVG)


def bounded_file(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Not a regular, bounded input: {path.name}")
    return path.read_bytes()


def safe_svg(path: Path) -> ET.Element:
    raw = bounded_file(path, 1024 * 1024)
    text = raw.decode("utf-8-sig")
    # Disallow DTD/entities and any processing instruction except the XML declaration.
    content = re.sub(r"^\s*<\?xml\s+[^?]*\?>", "", text, count=1)
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)|<\?", content, re.I):
        raise ValueError(f"{path.name}: document types, entities and processing instructions are unsupported")
    root = ET.fromstring(raw)
    if root.tag != f"{{{SVG}}}svg" or "viewBox" not in root.attrib:
        raise ValueError(f"{path.name}: expected standalone SVG with a viewBox")
    box = [float(part) for part in re.split(r"[\s,]+", root.attrib["viewBox"].strip())]
    if len(box) != 4 or not all(math.isfinite(n) and abs(n) <= 1e6 for n in box) or min(box[2:]) <= 0:
        raise ValueError(f"{path.name}: invalid viewBox")
    for node in root.iter():
        if node.tag not in {f"{{{SVG}}}{tag}" for tag in SVG_TAGS} or (
                node is not root and node.tag == f"{{{SVG}}}svg"):
            raise ValueError(f"{path.name}: unsupported SVG element")
        if (node.text or "").strip() or (node.tail or "").strip():
            raise ValueError(f"{path.name}: embedded SVG text is unsupported")
        for key, value in node.attrib.items():
            if key not in SVG_ATTRIBUTES or re.search(r"url\s*\(|(?:https?|file|data):|@", value, re.I):
                raise ValueError(f"{path.name}: unsupported SVG attribute {key!r}")
            if key in {"fill", "stroke"} and not re.fullmatch(
                    r"(?:#[0-9a-f]{3,8}|[a-z]+)", value, re.I):
                raise ValueError(f"{path.name}: unsupported paint")
            if key == "d" and not re.fullmatch(r"[MmZzLlHhVvCcSsQqTtAa0-9eE+.,\-\s]+", value):
                raise ValueError(f"{path.name}: invalid path data")
    return root


def glyph_path(root: ET.Element) -> dict[str, str] | None:
    # The launcher renders one path with even-odd fill. A complex/translated icon can
    # still be used by the native atlas, but must keep the original launcher fallback.
    nodes = list(root.iter())
    paths = [node for node in nodes if node.tag == f"{{{SVG}}}path"]
    if len(paths) != 1 or not paths[0].get("d") or any(
            node.tag not in {f"{{{SVG}}}{tag}" for tag in ("svg", "g", "path")} or
            "transform" in node.attrib or "stroke" in node.attrib for node in nodes):
        return None
    return {"viewBox": root.attrib["viewBox"], "path": paths[0].attrib["d"]}


def png(path: Path, allowed_size) -> Image.Image:
    # Check bounds before decoding. Pillow also checks PNG integrity when loading.
    raw = bounded_file(path, 16 * 1024 * 1024)
    with Image.open(BytesIO(raw)) as bitmap:
        if bitmap.format != "PNG" or not allowed_size(bitmap.size):
            raise ValueError(f"{path.name}: unexpected PNG dimensions")
        bitmap.load()
        return bitmap.convert("RGBA")


def icon(path: Path, inkscape: str) -> tuple[Image.Image, dict[str, str] | None]:
    launcher = None
    if path.suffix.casefold() == ".svg":
        root = safe_svg(path)
        launcher = glyph_path(root)
        executable = shutil.which(inkscape)
        if not executable:
            raise ValueError("SVG rasterization needs local Inkscape; or provide a transparent square PNG")
        with tempfile.TemporaryDirectory() as temp:
            local_svg = Path(temp) / "icon.svg"
            output = Path(temp) / "icon.png"
            # Feed the allowlisted tree, not the original untrusted document.
            local_svg.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
            subprocess.run([executable, str(local_svg), "--export-width=96", "--export-height=96",
                            "--export-background-opacity=0", f"--export-filename={output}"],
                           check=True, stdout=subprocess.DEVNULL, timeout=30)
            bitmap = png(output, lambda size: size == (96, 96))
    else:
        bitmap = png(path, lambda size: 1 <= size[0] == size[1] <= 1024)
        bitmap = bitmap.resize((96, 96), Image.Resampling.LANCZOS)
    # Native icons are white alpha masks. Transparent border prevents atlas bleed.
    result = Image.new("L", (98, 98))
    result.paste(bitmap.getchannel("A"), (1, 1))
    return result, launcher


def spritesheet(path: Path) -> Image.Image:
    original = png(path, lambda size: size in ((FRAMES * FRAME_SIZE, FRAME_SIZE),
                                               (FRAMES * FRAME_SIZE * 2, FRAME_SIZE * 2)))
    if original.getchannel("A").getextrema() != (255, 255):
        raise ValueError("Rare badge sprite strip must be opaque RGB artwork")
    source = original.convert("RGB")
    source_size = source.height
    atlas = Image.new("RGB", (COLUMNS * STRIDE, ROWS * STRIDE), (66, 175, 13))
    for i in range(FRAMES):
        frame = source.crop((i * source_size, 0, (i + 1) * source_size, source_size))
        if source_size != FRAME_SIZE:
            frame = frame.resize((FRAME_SIZE, FRAME_SIZE), Image.Resampling.BOX)
        x, y = (i % COLUMNS) * STRIDE, (i // COLUMNS) * STRIDE
        atlas.paste(frame, (x + 1, y + 1))
        atlas.paste(frame.crop((0, 0, 1, FRAME_SIZE)), (x, y + 1))
        atlas.paste(frame.crop((FRAME_SIZE - 1, 0, FRAME_SIZE, FRAME_SIZE)), (x + STRIDE - 1, y + 1))
        atlas.paste(frame.crop((0, 0, FRAME_SIZE, 1)), (x + 1, y))
        atlas.paste(frame.crop((0, FRAME_SIZE - 1, FRAME_SIZE, FRAME_SIZE)), (x + 1, y + STRIDE - 1))
        for dx, sx in ((0, 0), (STRIDE - 1, FRAME_SIZE - 1)):
            for dy, sy in ((0, 0), (STRIDE - 1, FRAME_SIZE - 1)):
                atlas.putpixel((x + dx, y + dy), frame.getpixel((sx, sy)))
    return atlas


def pack(raw: bytes, channels: int) -> bytes:
    """Emit 1-128 identical or literal pixels; no row padding in the stream."""
    if channels not in (1, 3) or len(raw) % channels:
        raise ValueError("Expected complete alpha or RGB pixels")
    pixels = [raw[i:i+channels] for i in range(0, len(raw), channels)]
    out = bytearray()
    i = 0
    while i < len(pixels):
        repeat = 1
        while repeat < 128 and i + repeat < len(pixels) and pixels[i + repeat] == pixels[i]:
            repeat += 1
        if repeat >= 2:
            out.append(0x80 | (repeat - 1))
            out.extend(pixels[i])
            i += repeat
            continue
        j = i + 1
        while j < len(pixels) and j - i < 128:
            if j + 1 < len(pixels) and pixels[j] == pixels[j + 1]:
                break
            j += 1
        out.append(j - i - 1)
        out.extend(b"".join(pixels[i:j]))
        i = j
    # Independently unpack and compare before emitting source.
    restored = bytearray()
    i = 0
    while i < len(out):
        control = out[i]
        i += 1
        count = (control & 127) + 1
        if control & 128:
            restored.extend(out[i:i+channels] * count)
            i += channels
        else:
            restored.extend(out[i:i+count*channels])
            i += count * channels
    if restored != raw:
        raise AssertionError("Packed pixels failed round-trip")
    return bytes(out)


def write_local(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False,
                                     newline="\n", prefix=".toast-import-") as f:
        f.write(text)
        temporary = Path(f.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def import_art(repo: Path, source: Path, inkscape: str, replace: bool = False) -> None:
    if Image is None:
        raise ValueError("The offline asset importer needs Pillow (python -m pip install Pillow)")
    if not (repo / "src/gpu/achievement_toast_asset.h").is_file() or not (
            repo / "launcher/src/components/Achievements.tsx").is_file():
        raise ValueError("Expected SludgeMu source checkout")
    header_out, glyph_out = repo / ART_HEADER, repo / LAUNCHER_GLYPH
    for output in (header_out, glyph_out):
        if output.parent.is_symlink() or output.is_symlink() or not output.resolve().is_relative_to(repo.resolve()):
            raise ValueError("Refusing to write through a private payload symlink")
        if output.exists() and (not replace or not output.read_text(encoding="utf-8").startswith(MARKER)):
            raise ValueError(f"{output.name} exists; --replace only replaces this tool's own prior payload")
    assets = []
    launcher = None
    for name, stem in ICONS:
        if stem is None:
            assets.append((name, None, 1))
            continue
        choices = [source / f"{stem}{extension}" for extension in (".svg", ".png")
                   if (source / f"{stem}{extension}").exists()]
        if len(choices) > 1:
            raise ValueError(f"Use only one of {stem}.svg or {stem}.png")
        if choices:
            mask, path = icon(choices[0], inkscape)
            if name == "gamerscore":
                launcher = path
            assets.append((name, mask, 1))
        else:
            assets.append((name, None, 1))
    strip = source / "spritesheet.png"
    assets.append(("rare_sheet", spritesheet(strip) if strip.exists() else None, 3))
    if not any(image is not None for _, image, _ in assets):
        raise ValueError("No matching local icon or sprite files were found")

    header = [MARKER, "#pragma once", "#include <array>",
              '#include "gpu/achievement_toast_asset.h"', "namespace private_toast_assets {"]
    for name, image, channels in assets:
        if image is None:
            continue
        packed = pack(image.tobytes(), channels)
        print(f"{name}: {image.width}x{image.height}, {len(packed)} packed bytes")
        header.append(f"inline constexpr u8 {name}_data[] = {{")
        for start in range(0, len(packed), 24):
            header.append("    " + ", ".join(f"0x{byte:02x}" for byte in packed[start:start+24]) + ",")
        header.append("};")
    header.append("inline constexpr std::array<achievement_banner::PackedImage, 5> images{{")
    for name, image, channels in assets:
        if image is None:
            header.append(f"    {{0, 0, {channels}, {{}}}},")
        else:
            header.append(f"    {{{image.width}, {image.height}, {channels}, {name}_data}},")
    header.extend(["}};", "} // namespace private_toast_assets", ""])
    write_local(header_out, "\n".join(header))
    if launcher:
        write_local(glyph_out, MARKER + "\nexport default " + json.dumps(launcher, indent=2) + ";\n")
    elif glyph_out.exists():
        glyph_out.unlink()  # --replace checked this is our own generated file.
    print("Private payload generated. Rebuild the native host and launcher; do not redistribute unlicensed art.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local folder containing user-owned toast artwork")
    parser.add_argument("--inkscape", default="inkscape", help="Path to installed Inkscape for SVG inputs")
    parser.add_argument("--replace", action="store_true", help="Replace only this tool's prior generated payload")
    args = parser.parse_args()
    try:
        import_art(Path(__file__).resolve().parent.parent, args.source.resolve(), args.inkscape, args.replace)
    except (ValueError, OSError, ET.ParseError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Toast import failed: {error}\n")


if __name__ == "__main__":
    main()
