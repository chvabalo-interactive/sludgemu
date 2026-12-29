import random
import shutil
import tempfile
import unittest
from pathlib import Path

import import_toast_art as art

G = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="M1 1L15 1L15 15Z"/></svg>'


class ToastImportTests(unittest.TestCase):
    def test_svg_subset_and_rejections(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "G.svg"
            path.write_text(G, encoding="utf-8")
            self.assertEqual(art.glyph_path(art.safe_svg(path))["viewBox"], "0 0 16 16")
            for bad in (
                '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///private">]>' + G,
                G.replace("</svg>", "<script/></svg>"),
                G.replace("</svg>", '<image href="https://invalid.invalid/a.png"/></svg>'),
                G.replace("<path", '<path onclick="alert(1)"'),
                G.replace("<path", '<path style="fill:red"'),
                G.replace("<path", '<path fill="url(https://invalid.invalid/a.svg)"'),
                G.replace("0 0 16 16", "0 0 0 16"),
                '<?xml-stylesheet href="file:///private"?>' + G,
            ):
                with self.subTest(bad=bad):
                    path.write_text(bad, encoding="utf-8")
                    with self.assertRaises((ValueError, art.ET.ParseError)):
                        art.safe_svg(path)

    def test_pack_stream(self):
        rng = random.Random(551)
        for channels in (1, 3):
            raw = b"".join(bytes(rng.randrange(256) for _ in range(channels)) for _ in range(400))
            raw += b"\xe3" * channels * 270
            packed = art.pack(raw, channels)
            restored = bytearray()
            pos = 0
            while pos < len(packed):
                control = packed[pos]
                pos += 1
                count = (control & 127) + 1
                width = channels if control & 128 else channels * count
                data = packed[pos:pos + width]
                self.assertEqual(len(data), width)
                restored.extend(data * count if control & 128 else data)
                pos += width
            self.assertEqual(restored, raw)

    @unittest.skipIf(art.Image is None, "optional Pillow not installed")
    def test_sheet_layout_and_padding(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "spritesheet.png"
            for scale in (1, 2):
                size = art.FRAME_SIZE * scale
                strip = art.Image.new("RGB", (art.FRAMES * size, size))
                for i in range(art.FRAMES):
                    strip.paste((i, 255 - i, 64), (i * size, 0, (i + 1) * size, size))
                strip.save(path, format="PNG")
                packed = art.spritesheet(path)
                self.assertEqual(packed.size, (art.COLUMNS * art.STRIDE, art.ROWS * art.STRIDE))
                for i in (0, 11, 12, art.FRAMES - 1):
                    x, y = (i % art.COLUMNS) * art.STRIDE, (i // art.COLUMNS) * art.STRIDE
                    expected = (i, 255 - i, 64)
                    for dx, dy in ((0, 0), (1, 1), (76, 76), (0, 33), (75, 1)):
                        self.assertEqual(packed.getpixel((x + dx, y + dy)), expected)

    @unittest.skipIf(art.Image is None or shutil.which("inkscape") is None,
                     "optional Pillow or Inkscape not installed")
    def test_import_only_local_optional_art(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "repo"
            for relative in ("src/gpu/achievement_toast_asset.h", "launcher/src/components/Achievements.tsx"):
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            source = root / "inputs"
            source.mkdir()
            (source / "G.svg").write_text(G, encoding="utf-8")
            # Deliberately present a logo override: it must never be embedded.
            (source / "xbox.svg").write_text("not an SVG", encoding="utf-8")
            art.import_art(repo, source, "inkscape")
            header = (repo / art.ART_HEADER).read_text(encoding="utf-8")
            self.assertIn("std::array<achievement_banner::PackedImage, 5>", header)
            self.assertIn("{98, 98, 1, gamerscore_data}", header)
            self.assertNotIn("reserved_logo_data", header)
            self.assertTrue((repo / art.LAUNCHER_GLYPH).is_file())
            with self.assertRaises(ValueError):
                art.import_art(repo, source, "inkscape")
            art.import_art(repo, source, "inkscape", replace=True)


if __name__ == "__main__":
    unittest.main()
