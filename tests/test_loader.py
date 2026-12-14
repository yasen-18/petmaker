"""imaging.loader and imaging.convert: every kind of picture a person might hand us.

All test pictures are made on the fly in a temporary folder.
"""
from __future__ import annotations

import _env  # must come first: offscreen Qt, temp data folder

import gc
import io
import logging
import random
import re
import shutil
import struct
import tempfile
import time
import unittest
import warnings
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, features

from appinfo import FriendlyError
from imaging import convert, loader
from imaging.loader import MAX_SIDE, TINY_SIDE, LoadedImage, load_bytes, load_path, load_qimage

# Words a person with no technical background should never see from us.
BANNED_ANY_CASE = ("error", "exception", "decode", "alpha", "codec", "traceback", "errno")
BANNED_EXACT = ("PIL", "None")


def setUpModule() -> None:
    # The loader logs every refused picture at WARNING; keep test output readable.
    quiet = logging.NullHandler()
    log = logging.getLogger("imaging.loader")
    log.addHandler(quiet)
    previous = log.propagate
    log.propagate = False

    def restore() -> None:
        log.removeHandler(quiet)
        log.propagate = previous

    unittest.addModuleCleanup(restore)


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def crafted_png(width: int, height: int) -> bytes:
    """A tiny, valid-looking PNG whose header claims width x height (RGBA, 8 bit)."""
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(b"\x00" * 64))
        + png_chunk(b"IEND", b"")
    )


def ftyp_box(brand: bytes, compatible: tuple[bytes, ...]) -> bytes:
    body = b"ftyp" + brand + b"\x00\x00\x00\x00" + b"".join(compatible)
    return struct.pack(">I", len(body) + 4) + body


def colours(img: Image.Image) -> set[tuple[int, ...]]:
    return {tuple(c) for c in np.asarray(img).reshape(-1, len(img.getbands()))}


def png_bytes(img: Image.Image, **params) -> bytes:
    out = io.BytesIO()
    img.save(out, "PNG", **params)
    return out.getvalue()


class _Base(unittest.TestCase):
    """Temp folder per test and helpers that check a FriendlyError is really friendly."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="petmaker-loader-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, name: str) -> Path:
        return self.tmp / name

    def save(self, img: Image.Image, name: str, fmt: str | None = None, **params) -> Path:
        path = self.path(name)
        img.save(path, fmt, **params)
        return path

    def write(self, name: str, data: bytes) -> Path:
        path = self.path(name)
        path.write_bytes(data)
        return path

    def assert_loaded(self, result: LoadedImage) -> Image.Image:
        self.assertIsInstance(result, LoadedImage)
        img = result.image
        self.assertEqual(img.mode, "RGBA")
        self.assertLessEqual(max(img.size), MAX_SIDE)
        self.assertGreaterEqual(min(img.size), 1)
        self.assertTrue(result.name)
        self.assertLessEqual(len(result.name), 24)
        return img

    def assert_friendly(self, message: str) -> None:
        self.assertTrue(message.strip(), "empty message")
        lowered = message.lower()
        for word in BANNED_ANY_CASE:
            self.assertNotIn(word, lowered, f"jargon {word!r} in: {message}")
        for word in BANNED_EXACT:
            self.assertIsNone(re.search(rf"\b{word}\b", message), f"jargon {word!r} in: {message}")
        self.assertNotIn(str(self.tmp), message, "the message must not show where the file is")
        self.assertNotIn("\\", message)
        self.assertLess(len(message), 260)

    def assert_fails(self, call, *args, contains: str | None = None, **kwargs) -> FriendlyError:
        """call(*args) must raise FriendlyError (and nothing else) with a friendly message."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # a leaked Pillow warning would fail the test
            try:
                call(*args, **kwargs)
            except FriendlyError as exc:
                problem = exc
            except BaseException as exc:   # noqa: BLE001 - that's exactly what we're checking
                self.fail(f"expected FriendlyError, got {type(exc).__name__}: {exc}")
            else:
                self.fail("expected FriendlyError, but the picture loaded")
        self.assert_friendly(problem.message)
        self.assertIsInstance(problem.detail, str)   # the technical part goes to the log
        if contains:
            self.assertIn(contains.lower(), problem.message.lower())
        return problem


class NormalPictures(_Base):
    def picture(self, size=(160, 120)) -> Image.Image:
        img = Image.new("RGB", size, (30, 140, 220))
        img.paste((250, 200, 40), (40, 30, 120, 90))
        return img

    def check_colours(self, img: Image.Image, tolerance: int) -> None:
        outside = img.getpixel((5, 5))
        inside = img.getpixel((80, 60))
        for got, want in ((outside, (30, 140, 220, 255)), (inside, (250, 200, 40, 255))):
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - w), tolerance, f"{got} vs {want}")

    def test_common_formats(self) -> None:
        for name, params, tolerance in (
            ("cat.png", {}, 0),
            ("cat.jpg", {"quality": 95}, 12),
            ("cat.jpeg", {"quality": 95}, 12),
            ("cat.webp", {"lossless": True}, 0),
            ("cat.gif", {}, 0),
            ("cat.bmp", {}, 0),
            ("cat.tif", {}, 0),
            ("cat.avif", {"quality": 95}, 12),
        ):
            if name.endswith(".avif") and not features.check("avif"):
                continue
            with self.subTest(name=name):
                result = load_path(self.save(self.picture(), name, **params))
                img = self.assert_loaded(result)
                self.assertEqual(img.size, (160, 120))
                self.assertEqual(result.original_size, (160, 120))
                self.assertFalse(result.downscaled)
                self.assertFalse(result.upscaled)
                self.assertEqual(result.notes, [])
                self.assertEqual(result.name, "Cat")
                self.check_colours(img, tolerance)
                self.assertEqual(img.getextrema()[3], (255, 255))

    def test_str_path_and_quoted_path(self) -> None:
        path = self.save(self.picture(), "my_dog.png")
        self.assertEqual(load_path(str(path)).name, "My dog")
        self.assertEqual(load_path(f'"{path}"').name, "My dog")      # Explorer's "Copy as path"
        self.assertEqual(load_path(path.as_uri()).name, "My dog")   # file:///C:/...

    def test_content_decides_not_the_name(self) -> None:
        jpeg = self.save(self.picture(), "really_a_jpeg.png", "JPEG", quality=95)
        self.check_colours(self.assert_loaded(load_path(jpeg)), 12)
        png = self.save(self.picture(), "really_a_png.jpg", "PNG")
        self.check_colours(self.assert_loaded(load_path(png)), 0)
        no_ext = self.save(self.picture(), "no_extension", "PNG")
        self.check_colours(self.assert_loaded(load_path(no_ext)), 0)

    def test_single_colour_picture_still_loads(self) -> None:
        img = self.assert_loaded(load_path(self.save(Image.new("RGB", (200, 150), (255, 255, 255)), "white.png")))
        self.assertEqual(colours(img), {(255, 255, 255, 255)})

    def test_result_is_independent_and_has_no_metadata(self) -> None:
        for img in (self.picture(), self.picture().convert("RGBA")):
            with self.subTest(mode=img.mode):
                result = load_path(self.save(img, "cat.png", dpi=(300, 300)))
                # A plain image, not the (closed) file reader Pillow opened.
                self.assertIs(type(result.image), Image.Image)
                self.assertEqual(result.image.info, {})
                self.assertEqual(result.image.getpixel((80, 60)), (250, 200, 40, 255))
                result.image.putpixel((0, 0), (1, 2, 3, 4))   # writable


class Transparency(_Base):
    def test_transparent_png_keeps_its_transparency(self) -> None:
        img = Image.new("RGBA", (200, 160), (0, 0, 0, 0))
        img.paste((255, 80, 80, 255), (50, 40, 150, 120))
        img.paste((40, 200, 90, 100), (0, 0, 20, 20))
        out = self.assert_loaded(load_path(self.save(img, "sticker.png")))
        self.assertEqual(out.getpixel((100, 80)), (255, 80, 80, 255))
        self.assertEqual(out.getpixel((190, 150))[3], 0)
        self.assertEqual(out.getpixel((10, 10)), (40, 200, 90, 100))

    def test_palette_png_with_transparent_index(self) -> None:
        img = Image.new("P", (120, 100), 0)
        img.putpalette([0, 0, 0, 255, 0, 0, 0, 0, 255] + [0] * (256 - 3) * 3)
        img.paste(1, (30, 20, 90, 80))
        img.paste(2, (0, 0, 10, 10))
        out = self.assert_loaded(load_path(self.save(img, "palette.png", transparency=0)))
        self.assertEqual(out.getpixel((60, 50)), (255, 0, 0, 255))
        self.assertEqual(out.getpixel((5, 5)), (0, 0, 255, 255))
        self.assertEqual(out.getpixel((110, 90))[3], 0)

    def test_palette_png_with_partial_transparency(self) -> None:
        img = Image.new("P", (120, 100), 0)
        img.putpalette([10, 20, 30, 255, 255, 255, 200, 50, 50] + [0] * (256 - 3) * 3)
        img.paste(1, (30, 20, 90, 80))
        img.paste(2, (0, 0, 10, 10))
        out = self.assert_loaded(load_path(self.save(img, "soft.png", transparency=b"\x00\x80\xff")))
        self.assertEqual(out.getpixel((110, 90))[3], 0)
        self.assertEqual(out.getpixel((60, 50)), (255, 255, 255, 128))
        self.assertEqual(out.getpixel((5, 5)), (200, 50, 50, 255))

    def test_rgb_png_with_transparent_colour(self) -> None:
        img = Image.new("RGB", (120, 100), (0, 255, 0))
        img.paste((200, 30, 30), (30, 20, 90, 80))
        out = self.assert_loaded(load_path(self.save(img, "key.png", transparency=(0, 255, 0))))
        self.assertEqual(out.getpixel((5, 5))[3], 0)
        self.assertEqual(out.getpixel((60, 50)), (200, 30, 30, 255))

    def test_grey_with_transparency_la(self) -> None:
        img = Image.new("LA", (120, 100), (90, 0))
        img.paste((200, 255), (30, 20, 90, 80))
        img.paste((50, 128), (0, 0, 10, 10))
        out = self.assert_loaded(load_path(self.save(img, "grey.png")))
        self.assertEqual(out.getpixel((60, 50)), (200, 200, 200, 255))
        self.assertEqual(out.getpixel((110, 90))[3], 0)
        self.assertEqual(out.getpixel((5, 5)), (50, 50, 50, 128))

    def test_one_bit_picture(self) -> None:
        img = Image.new("1", (120, 100), 0)
        img.paste(1, (30, 20, 90, 80))
        for name in ("ink.png", "ink.bmp", "ink.gif", "ink.tif"):
            with self.subTest(name=name):
                out = self.assert_loaded(load_path(self.save(img, name)))
                self.assertEqual(out.getpixel((60, 50)), (255, 255, 255, 255))
                self.assertEqual(out.getpixel((5, 5)), (0, 0, 0, 255))
                self.assertEqual(colours(out), {(0, 0, 0, 255), (255, 255, 255, 255)})

    def test_gif_with_transparency_and_three_frames_uses_the_first(self) -> None:
        frames = []
        for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255)):
            frame = Image.new("P", (120, 100), 0)
            frame.putpalette([0, 0, 0, *colour] + [0] * (256 - 2) * 3)
            frame.paste(1, (30, 20, 90, 80))
            frames.append(frame)
        path = self.path("bounce.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], transparency=0,
                       duration=100, loop=0, disposal=2, optimize=False)
        with Image.open(path) as check:
            self.assertEqual(check.n_frames, 3)
            self.assertEqual(check.info.get("transparency"), 0)
        result = load_path(path)
        out = self.assert_loaded(result)
        self.assertEqual(out.getpixel((60, 50)), (255, 0, 0, 255))
        self.assertEqual(out.getpixel((5, 5))[3], 0)
        visible = {c[:3] for c in colours(out) if c[3]}
        self.assertEqual(visible, {(255, 0, 0)})
        self.assertTrue(result.notes, "a moving picture should get a note")
        for note in result.notes:
            self.assert_friendly(note)

    def test_animated_webp_and_apng_use_the_first_frame(self) -> None:
        frames = [Image.new("RGBA", (120, 100), (0, 0, 0, 0)) for _ in range(3)]
        for frame, colour in zip(frames, ((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255))):
            frame.paste(colour, (30, 20, 90, 80))
        for name, params in (("wave.webp", {"lossless": True}), ("wave.png", {})):
            with self.subTest(name=name):
                path = self.path(name)
                frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, **params)
                with Image.open(path) as check:
                    self.assertEqual(check.n_frames, 3)
                out = self.assert_loaded(load_path(path))
                self.assertEqual(out.getpixel((60, 50)), (255, 0, 0, 255))
                self.assertEqual(out.getpixel((5, 5))[3], 0)


class ColourModes(_Base):
    def test_cmyk_jpeg(self) -> None:
        img = Image.new("CMYK", (120, 100), (0, 255, 255, 0))   # red
        img.paste((255, 0, 255, 0), (30, 20, 90, 80))          # green
        path = self.save(img, "print.jpg", quality=95)
        with Image.open(path) as check:
            self.assertEqual(check.mode, "CMYK")
        out = self.assert_loaded(load_path(path))
        r, g, b, a = out.getpixel((5, 5))
        self.assertTrue(r > 220 and g < 40 and b < 40, (r, g, b))
        r, g, b, a = out.getpixel((60, 50))
        self.assertTrue(r < 40 and g > 220 and b < 40, (r, g, b))
        self.assertEqual(a, 255)

    def test_cmyk_tiff_and_lab_tiff(self) -> None:
        base = Image.new("RGB", (120, 100), (200, 60, 40))
        for mode in ("CMYK", "LAB", "YCbCr"):
            with self.subTest(mode=mode):
                out = self.assert_loaded(load_path(self.save(base.convert(mode), f"{mode}.tif")))
                for got, want in zip(out.getpixel((50, 50)), (200, 60, 40, 255)):
                    self.assertLessEqual(abs(got - want), 4)

    def test_16_bit_grey_png_gradient_stays_a_gradient(self) -> None:
        ramp = np.linspace(0, 65535, 256).round().astype(np.uint16)
        img = Image.fromarray(np.tile(ramp, (100, 1)))
        path = self.save(img, "depth.png")
        with Image.open(path) as check:
            self.assertTrue(check.mode.startswith("I"), check.mode)
        out = self.assert_loaded(load_path(path))
        row = np.asarray(out)[50, :, 0].astype(int)
        self.assertLess(row[0], 5)
        self.assertGreater(row[-1], 250)
        self.assertLess(abs(row[128] - 128), 6)
        self.assertTrue(np.all(np.diff(row) >= 0), "should rise steadily from left to right")
        self.assertGreater(len(set(row.tolist())), 200)

    def test_16_bit_rgb_and_rgba_png(self) -> None:
        # Pillow cannot write 16-bit colour PNGs, so build one by hand.
        width, height = 100, 100
        for colour_type, channels in ((2, 3), (6, 4)):
            with self.subTest(colour_type=colour_type):
                pixel = struct.pack(">" + "H" * channels, *(65535, 32768, 0, 32768)[:channels])
                rows = b"".join(b"\x00" + pixel * width for _ in range(height))
                header = struct.pack(">IIBBBBB", width, height, 16, colour_type, 0, 0, 0)
                data = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
                        + png_chunk(b"IDAT", zlib.compress(rows)) + png_chunk(b"IEND", b""))
                out = self.assert_loaded(load_bytes(data, "deep.png"))
                r, g, b, a = out.getpixel((10, 10))
                self.assertEqual((r, b), (255, 0))
                self.assertLessEqual(abs(g - 128), 1)
                self.assertLessEqual(abs(a - (128 if channels == 4 else 255)), 1)

    def test_transparent_colour_in_low_bit_and_16_bit_pngs(self) -> None:
        def build(depth: int, colour_type: int, rows: bytes, trns: bytes, width: int, height: int) -> bytes:
            header = struct.pack(">IIBBBBB", width, height, depth, colour_type, 0, 0, 0)
            return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header) + png_chunk(b"tRNS", trns)
                    + png_chunk(b"IDAT", zlib.compress(rows)) + png_chunk(b"IEND", b""))

        width, height = 100, 100
        # 2-bit grey: left half value 3 (white, the transparent one), right half value 1.
        row = bytes([0xFF] * 13) + bytes([0x55] * 12)
        out = load_bytes(build(2, 0, (b"\x00" + row) * height, struct.pack(">H", 3), width, height), "g2.png").image
        self.assertEqual(out.getpixel((10, 10))[3], 0)
        self.assertEqual(out.getpixel((90, 10)), (85, 85, 85, 255))
        # 4-bit grey: transparent value 15.
        row = bytes([0xFF] * 25) + bytes([0x77] * 25)
        out = load_bytes(build(4, 0, (b"\x00" + row) * height, struct.pack(">H", 15), width, height), "g4.png").image
        self.assertEqual(out.getpixel((10, 10))[3], 0)
        self.assertEqual(out.getpixel((90, 10)), (119, 119, 119, 255))
        # 16-bit colour with a transparent colour key.
        key, other = struct.pack(">HHH", 0, 65535, 0), struct.pack(">HHH", 65535, 0, 0)
        row = key * 50 + other * 50
        out = load_bytes(build(16, 2, (b"\x00" + row) * height, key, width, height), "c16.png").image
        self.assertEqual(out.getpixel((10, 10))[3], 0)
        self.assertEqual(out.getpixel((90, 10)), (255, 0, 0, 255))
        # 16-bit grey with a transparent value (Pillow writes this one itself).
        grey = np.full((height, width), 40000, dtype=np.uint16)
        grey[:, :50] = 0
        out = load_bytes(png_bytes(Image.fromarray(grey), transparency=0), "g16.png").image
        self.assertEqual(out.getpixel((10, 10))[3], 0)
        self.assertEqual(out.getpixel((90, 10)), (156, 156, 156, 255))

    def test_32_bit_and_float_grey_tiff_are_scaled_not_white(self) -> None:
        ramp = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (100, 1))
        for name, img in (
            ("float.tif", Image.fromarray(ramp, "F")),
            ("int.tif", Image.fromarray((ramp * 100000).astype(np.int32), "I")),
        ):
            with self.subTest(name=name):
                out = self.assert_loaded(load_path(self.save(img, name)))
                row = np.asarray(out)[50, :, 0].astype(int)
                self.assertLess(row[0], 5)
                self.assertGreater(row[-1], 250)
                self.assertTrue(np.all(np.diff(row) >= 0))

    def test_every_mode_converts(self) -> None:
        """loader.to_rgba (also used by convert.pil_to_qimage) for every Pillow mode."""
        rgb = Image.new("RGB", (8, 6), (200, 100, 50))
        expected = (200, 100, 50, 255)
        images = {
            "RGB": (rgb, expected, 1),
            "RGBA": (rgb.convert("RGBA"), expected, 0),
            "RGBX": (rgb.convert("RGBX"), expected, 0),
            "RGBa": (Image.new("RGBa", (8, 6), (100, 50, 25, 128)), (199, 99, 49, 128), 1),
            "CMYK": (rgb.convert("CMYK"), expected, 1),
            "YCbCr": (rgb.convert("YCbCr"), expected, 2),
            "LAB": (rgb.convert("LAB"), expected, 2),
            "HSV": (rgb.convert("HSV"), expected, 2),
            "L": (Image.new("L", (8, 6), 77), (77, 77, 77, 255), 0),
            "LA": (Image.new("LA", (8, 6), (77, 128)), (77, 77, 77, 128), 0),
            "La": (Image.new("La", (8, 6), (50, 128)), (100, 100, 100, 128), 1),
            "P": (rgb.convert("P", palette=Image.Palette.ADAPTIVE), expected, 0),
            "PA": (rgb.convert("P", palette=Image.Palette.ADAPTIVE).convert("PA"), expected, 0),
            "1": (Image.new("1", (8, 6), 1), (255, 255, 255, 255), 0),
            "I": (Image.new("I", (8, 6), 200), (200, 200, 200, 255), 0),
            "F": (Image.new("F", (8, 6), 0.5), (128, 128, 128, 255), 1),
        }
        for mode in ("I;16", "I;16L", "I;16B", "I;16N"):
            images[mode] = (Image.new(mode, (8, 6), 32896), (128, 128, 128, 255), 1)
        for mode, (img, want, tolerance) in images.items():
            with self.subTest(mode=mode):
                self.assertEqual(img.mode, mode)
                out = loader.to_rgba(img)
                self.assertEqual(out.mode, "RGBA")
                self.assertEqual(out.size, (8, 6))
                for got, exp in zip(out.getpixel((3, 3)), want):
                    self.assertLessEqual(abs(got - exp), tolerance, f"{mode}: {out.getpixel((3, 3))} vs {want}")
                self.assertIsNot(out, img)

    def test_palette_with_transparency_is_not_changed_by_conversion(self) -> None:
        img = Image.new("P", (4, 4), 0)
        img.putpalette([0, 0, 0, 255, 0, 0] + [0] * 254 * 3)
        img.info["transparency"] = 0
        before = img.getpalette("RGBA")
        self.assertEqual(loader.to_rgba(img).getpixel((0, 0))[3], 0)
        self.assertEqual(img.getpalette("RGBA"), before)
        self.assertEqual(img.info.get("transparency"), 0)
        self.assertEqual(img.convert("RGB").getpixel((0, 0)), (0, 0, 0))


class Orientation(_Base):
    def marked(self) -> Image.Image:
        img = Image.new("RGB", (300, 200), (255, 255, 255))
        img.paste((255, 0, 0), (0, 0, 50, 50))   # red mark in the top-left corner as stored
        return img

    def test_exif_orientation_6_turns_the_picture_upright(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6   # "rotate 90 degrees clockwise to view"
        result = load_path(self.save(self.marked(), "phone.jpg", quality=95, exif=exif.tobytes()))
        out = self.assert_loaded(result)
        self.assertEqual(out.size, (200, 300))
        self.assertEqual(result.original_size, (200, 300))
        r, g, b, _ = out.getpixel((190, 10))   # top-left went to the top-right
        self.assertTrue(r > 200 and g < 60 and b < 60, (r, g, b))
        self.assertGreater(min(out.getpixel((10, 10))[:3]), 200)

    def test_every_orientation_matches_pillow(self) -> None:
        from PIL import ImageOps

        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[0x0112] = orientation
                path = self.save(self.marked(), f"o{orientation}.png", exif=exif.tobytes())
                with Image.open(path) as im:
                    want = ImageOps.exif_transpose(im).convert("RGBA")
                out = self.assert_loaded(load_path(path))
                self.assertEqual(out.tobytes(), want.tobytes())

    def test_damaged_photo_details_do_not_stop_the_load(self) -> None:
        for junk in (b"Exif\x00\x00" + b"\xde\xad\xbe\xef" * 10,
                     b"Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x05\x01\x12\x00\x03\xff\xff"):
            with self.subTest(junk=junk[:12]):
                out = self.assert_loaded(load_path(self.save(self.marked(), "odd.jpg", quality=90, exif=junk)))
                self.assertEqual(out.size, (300, 200))

    def test_orientation_on_a_huge_photo(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 8
        img = Image.new("RGB", (3000, 2250), (40, 90, 200))
        img.paste((255, 0, 0), (0, 0, 300, 300))   # stored top-left
        result = load_path(self.save(img, "big_phone.jpg", quality=80, exif=exif.tobytes()))
        self.assertEqual(result.original_size, (2250, 3000))
        self.assertEqual(result.image.size, (1536, 2048))
        self.assertTrue(result.downscaled)
        r, g, b, _ = result.image.getpixel((50, 2000))   # orientation 8: top-left ends bottom-left
        self.assertTrue(r > 200 and g < 60 and b < 60, (r, g, b))


class Sizes(_Base):
    def test_big_picture_fits_max_side_keeping_its_shape(self) -> None:
        img = Image.new("RGB", (5000, 4000), (20, 120, 60))
        img.paste((240, 240, 30), (1000, 1000, 4000, 3000))
        result = load_path(self.save(img, "huge.png", compress_level=1))
        out = self.assert_loaded(result)
        self.assertEqual(out.size, (2048, 1638))
        self.assertAlmostEqual(out.width / out.height, 5000 / 4000, places=2)
        self.assertEqual(result.original_size, (5000, 4000))
        self.assertTrue(result.downscaled)
        self.assertFalse(result.upscaled)
        self.assertEqual(out.getpixel((1024, 819)), (240, 240, 30, 255))

    def test_tall_picture_fits_too(self) -> None:
        out = self.assert_loaded(load_path(self.save(Image.new("RGB", (900, 3000), (9, 9, 9)), "tall.png")))
        self.assertEqual(out.size, (614, 2048))

    def test_shrinking_transparent_picture_leaves_no_dark_fringe(self) -> None:
        # Transparent pixels are black underneath; a naive resize would bleed that in.
        img = Image.new("RGBA", (4100, 2050), (0, 0, 0, 0))
        img.paste((255, 255, 255, 255), (1001, 501, 3001, 1501))
        out = self.assert_loaded(load_path(self.save(img, "white_box.png", compress_level=1)))
        arr = np.asarray(out)
        soft = (arr[..., 3] > 0) & (arr[..., 3] < 255)
        self.assertTrue(soft.any(), "expected soft edges after LANCZOS")
        self.assertGreaterEqual(int(arr[soft][:, :3].min()), 250, "dark fringe around the edge")

    def test_huge_jpeg_loads_fast(self) -> None:
        # Gradients plus fine grain: about as much detail to unpack as a real 27 MP photo (~6 MB).
        grain = np.random.default_rng(3).integers(0, 24, (450, 600, 3), dtype=np.uint8)
        rgb = np.tile(grain, (10, 10, 1))
        rgb[..., 0] += (np.arange(6000) // 24).astype(np.uint8)[None, :] // 2
        rgb[..., 1] += (np.arange(4500) // 18).astype(np.uint8)[:, None] // 2
        path = self.save(Image.fromarray(rgb), "camera.jpg", quality=90)
        del rgb
        self.assertGreater(path.stat().st_size, 3_000_000)
        start = time.perf_counter()
        result = load_path(path)
        took = time.perf_counter() - start
        self.assertLess(took, 1.5, f"took {took:.2f} s")
        self.assertEqual(result.image.size, (2048, 1536))
        self.assertEqual(result.original_size, (6000, 4500))
        self.assertTrue(result.downscaled)

    def test_tiny_picture_is_enlarged_with_hard_edges(self) -> None:
        rng = np.random.default_rng(7)
        palette = np.array([[255, 0, 0, 255], [0, 128, 255, 255], [255, 255, 255, 255], [0, 0, 0, 0]],
                           dtype=np.uint8)
        art = palette[rng.integers(0, 4, size=(16, 20))]
        source = Image.fromarray(art, "RGBA")
        result = load_path(self.save(source, "sprite.png"))
        out = self.assert_loaded(result)
        factor = -(-256 // 20)   # ceil(256 / longest side)
        self.assertEqual(factor, 13)
        self.assertEqual(out.size, (20 * factor, 16 * factor))
        self.assertTrue(result.upscaled)
        self.assertFalse(result.downscaled)
        self.assertEqual(result.original_size, (20, 16))
        self.assertTrue(colours(out) <= colours(source), "new in-between colours appeared")
        expected = np.repeat(np.repeat(art, factor, axis=0), factor, axis=1)
        self.assertTrue(np.array_equal(np.asarray(out), expected))
        self.assertEqual(len(result.notes), 1)
        self.assertIn("small", result.notes[0])
        self.assertIn("blocky", result.notes[0])
        self.assert_friendly(result.notes[0])

    def test_size_limits_for_enlarging(self) -> None:
        for size, want in (((1, 1), (256, 256)), ((95, 40), (285, 120)), ((96, 50), (96, 50)), ((4, 90), (12, 270))):
            with self.subTest(size=size):
                result = load_bytes(png_bytes(Image.new("RGB", size, (1, 2, 3))), "dot.png")
                self.assertEqual(result.image.size, want)
                self.assertEqual(result.upscaled, max(size) < TINY_SIDE)


class Problems(_Base):
    def test_missing_file(self) -> None:
        self.assert_fails(load_path, self.path("nope.png"), contains="couldn't find")
        self.assert_fails(load_path, str(self.path("gone") / "nope.png"), contains="couldn't find")
        self.assert_fails(load_path, "", contains="couldn't find")

    def test_folder(self) -> None:
        folder = self.path("holiday.png")
        folder.mkdir()
        self.assert_fails(load_path, folder, contains="folder")

    def test_empty_file(self) -> None:
        self.assert_fails(load_path, self.write("empty.png", b""), contains="empty")
        self.assert_fails(load_bytes, b"", "empty.png", contains="empty")

    def test_unreadable_file(self) -> None:
        path = self.save(Image.new("RGB", (100, 100)), "locked.png")
        with mock.patch.object(Path, "open", side_effect=PermissionError(13, "Access is denied")):
            self.assert_fails(load_path, path, contains="try again")

    def test_file_too_big(self) -> None:
        path = self.save(Image.new("RGB", (300, 300)), "big.png")
        with mock.patch.object(loader, "MAX_FILE_BYTES", 100):
            self.assert_fails(load_path, path, contains="too big")
            self.assert_fails(load_bytes, path.read_bytes(), "big.png", contains="too big")
        self.assertEqual(loader.MAX_FILE_BYTES, 200 * 1024 * 1024)

    def test_text_file_named_png(self) -> None:
        self.assert_fails(load_path, self.write("notes.png", b"Shopping list:\r\n- milk\r\n- cat food\r\n"),
                          contains="picture")
        self.assert_fails(load_bytes, b"hello there", "hello.jpg", contains="picture")

    def test_other_things_that_are_not_pictures(self) -> None:
        for name, data in (
            ("letter.pdf", b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n" * 5),
            ("letter.png", b"%PDF-1.4\n" + b"\x00" * 200),
            ("random.bin", bytes(random.Random(3).randrange(256) for _ in range(5000))),
            ("clip.mp4", ftyp_box(b"isom", (b"isom", b"mp41")) + b"\x00" * 400),
            ("project.psd", b"8BPS\x00\x01" + b"\x00" * 200),
        ):
            with self.subTest(name=name):
                self.assert_fails(load_path, self.write(name, data))

    def test_iphone_photo_gets_a_helpful_hint(self) -> None:
        heic = ftyp_box(b"heic", (b"mif1", b"heic")) + b"\x00" * 500
        for name, data in (("IMG_0042.HEIC", heic), ("pic.heif", heic), ("photo.jpg", heic),
                           ("pic.heic", b"not really anything")):
            with self.subTest(name=name):
                problem = self.assert_fails(load_path, self.write(name, data))
                self.assertIn("iPhone", problem.message)
                self.assertIn("JPG", problem.message)
                self.assertIn("Photos", problem.message)
        problem = self.assert_fails(load_bytes, heic, "IMG_1.heic")
        self.assertIn("iPhone", problem.message)

    def test_drawing_gets_a_helpful_hint(self) -> None:
        svg = (b'<?xml version="1.0" encoding="UTF-8"?>\n'
               b'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
               b'<circle cx="50" cy="50" r="40" fill="orange"/></svg>')
        for name, data in (("cat.svg", svg), ("cat.png", svg), ("cat.svg", b"garbage")):
            with self.subTest(name=name, data=data[:8]):
                problem = self.assert_fails(load_path, self.write(name, data))
                self.assertIn("PNG", problem.message)
                self.assertIn("drawing", problem.message)

    def test_truncated_png(self) -> None:
        noise = Image.fromarray(np.random.default_rng(1).integers(0, 256, (300, 300, 3), dtype=np.uint8))
        data = png_bytes(noise)
        for cut in (len(data) // 2, 40, 12):
            with self.subTest(cut=cut):
                self.assert_fails(load_path, self.write("cut.png", data[:cut]))

    def test_truncated_jpeg(self) -> None:
        noise = Image.fromarray(np.random.default_rng(2).integers(0, 256, (300, 300, 3), dtype=np.uint8))
        out = io.BytesIO()
        noise.save(out, "JPEG", quality=90)
        data = out.getvalue()
        for cut in (len(data) // 2, 300, 4):
            with self.subTest(cut=cut):
                self.assert_fails(load_path, self.write("cut.jpg", data[:cut]))

    def test_damaged_middle(self) -> None:
        data = bytearray(png_bytes(Image.new("RGB", (200, 200), (10, 200, 10))))
        data[60:80] = b"\xff" * 20
        self.assert_fails(load_bytes, bytes(data), "broken.png", contains="damaged")

    def test_picture_that_claims_to_be_gigantic_fails_fast(self) -> None:
        for width, height in ((40000, 40000), (12000, 11000), (1_000_000, 200)):
            with self.subTest(size=(width, height)):
                path = self.write("bomb.png", crafted_png(width, height))
                self.assertLess(path.stat().st_size, 200)
                start = time.perf_counter()
                self.assert_fails(load_path, path, contains="far too big")
                self.assertLess(time.perf_counter() - start, 0.5)

    def test_webp_that_claims_to_be_gigantic_fails_before_opening(self) -> None:
        # VP8X header: canvas 13000 x 13000 (169 MP: under Pillow's own hard stop).
        vp8x = b"VP8X" + struct.pack("<I", 10) + b"\x10\x00\x00\x00" + (12999).to_bytes(3, "little") * 2
        data = b"RIFF" + struct.pack("<I", 4 + len(vp8x) + 8) + b"WEBP" + vp8x + b"ALPH\x00\x00\x00\x00"
        self.assertEqual(loader._webp_canvas_size(data), (13000, 13000))
        with mock.patch.object(Image, "open", wraps=Image.open) as opened:
            self.assert_fails(load_bytes, data, "giant.webp", contains="far too big")
        opened.assert_not_called()
        # Real WebP headers of every kind give their true size.
        for params in ({"lossless": True}, {"quality": 80}, {"lossless": True, "exif": b"Exif\x00\x00"}):
            with self.subTest(params=params):
                out = io.BytesIO()
                Image.new("RGBA" if params.get("lossless") else "RGB", (321, 123), (1, 2, 3)).save(out, "WEBP", **params)
                self.assertEqual(loader._webp_canvas_size(out.getvalue()), (321, 123))

    def test_pillow_size_warnings_never_leak(self) -> None:
        # Shrink Pillow's own limits so a small picture trips its warning and its hard stop.
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = load_bytes(png_bytes(Image.new("RGB", (40, 40), (5, 6, 7))), "warned.png")
            self.assertEqual(result.image.getpixel((0, 0)), (5, 6, 7, 255))
            self.assert_fails(load_bytes, png_bytes(Image.new("RGB", (60, 60))), "stopped.png",
                              contains="far too big")

    def test_only_friendly_problems_escape_for_mangled_pictures(self) -> None:
        rng = random.Random(11)
        sources = []
        base = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
        base.paste((200, 30, 30, 255), (10, 10, 50, 40))
        for fmt, params in (("PNG", {}), ("JPEG", {}), ("GIF", {}), ("WEBP", {}), ("BMP", {}), ("TIFF", {})):
            out = io.BytesIO()
            (base.convert("RGB") if fmt in ("JPEG", "BMP") else base).save(out, fmt, **params)
            sources.append(out.getvalue())
        for i in range(240):
            data = bytearray(rng.choice(sources))
            for _ in range(rng.randint(1, 6)):
                pos = rng.randrange(len(data))
                if rng.random() < 0.7:
                    data[pos] = rng.randrange(256)
                else:
                    del data[pos:pos + rng.randint(1, 40)]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    result = load_bytes(bytes(data), "fuzz.png")
            except FriendlyError as exc:
                self.assert_friendly(exc.message)
            except BaseException as exc:   # noqa: BLE001
                self.fail(f"case {i}: {type(exc).__name__}: {exc}")
            else:
                self.assertEqual(result.image.mode, "RGBA")
                self.assertLessEqual(max(result.image.size), MAX_SIDE)

    def test_unexpected_trouble_becomes_friendly(self) -> None:
        path = self.save(Image.new("RGB", (100, 100)), "fine.png")
        with mock.patch.object(loader, "tidy_name", side_effect=RuntimeError("boom")):
            self.assert_fails(load_path, path, contains="something went wrong")
        with mock.patch.object(loader, "_finish", side_effect=RuntimeError("boom")):
            self.assert_fails(load_path, path)
        for target in ("_finish", "tidy_name"):
            with self.subTest(target=target), mock.patch.object(loader, target, side_effect=MemoryError()):
                self.assert_fails(load_path, path, contains="too big")
        from PySide6.QtGui import QColor, QImage

        q = QImage(120, 100, QImage.Format.Format_RGB32)
        q.fill(QColor(1, 2, 3))
        with mock.patch("imaging.convert.qimage_to_pil", side_effect=RuntimeError("boom")):
            self.assert_fails(load_qimage, q, contains="something went wrong")

    def test_all_messages_are_friendly(self) -> None:
        texts = [value for key, value in vars(loader).items()
                 if key.startswith(("_MSG_", "SMALL_", "MOVING_")) and isinstance(value, str)]
        texts += list(loader._KIND_MESSAGES.values())
        self.assertGreater(len(texts), 15)
        for text in texts:
            with self.subTest(text=text[:30]):
                self.assert_friendly(text)


class FromMemory(_Base):
    def test_load_bytes(self) -> None:
        img = Image.new("RGBA", (150, 120), (0, 0, 0, 0))
        img.paste((10, 20, 230, 255), (20, 20, 100, 100))
        result = load_bytes(png_bytes(img), "fluffy_cat-2.png")
        out = self.assert_loaded(result)
        self.assertEqual(result.name, "Fluffy cat 2")
        self.assertEqual(out.getpixel((50, 50)), (10, 20, 230, 255))
        self.assertEqual(out.getpixel((140, 110))[3], 0)
        self.assertEqual(load_bytes(png_bytes(img)).name, "My pet")
        self.assertEqual(load_bytes(bytearray(png_bytes(img)), "Rex").name, "Rex")
        self.assertEqual(load_bytes(memoryview(png_bytes(img)), r"C:\pics\Biscuit.png").name, "Biscuit")

    def test_load_bytes_sniffs_content(self) -> None:
        out = io.BytesIO()
        Image.new("RGB", (120, 100), (0, 200, 0)).save(out, "JPEG")
        result = load_bytes(out.getvalue(), "frog.png")
        self.assertEqual(result.name, "Frog")
        self.assertGreater(result.image.getpixel((50, 50))[1], 180)

    def test_names(self) -> None:
        for raw, want in (
            ("my_cat", "My cat"),
            ("Mr. Whiskers", "Mr. Whiskers"),
            ("  big--dog__photo  ", "Big dog photo"),
            ("Sir Fluffington the Third of Catshire", "Sir Fluffington the"),
            ("a" * 40, "A" + "a" * 23),
            ("___", "My pet"),
            ("", "My pet"),
            ("IMG_1234", "My pet"),
            ("Screenshot 2024-05-01 at 10.15.32", "My pet"),
            ("Puppy (1)", "Puppy"),
            ("Kitty - Copy", "Kitty"),
            ("Blob", "Blob"),
        ):
            with self.subTest(raw=raw):
                name = loader.tidy_name(raw)
                self.assertEqual(name, want)
                self.assertLessEqual(len(name), 24)
        path = self.save(Image.new("RGB", (100, 100)), "happy_little-tree.final.png")
        self.assertEqual(load_path(path).name, "Happy little tree.final")


class FromQt(_Base):
    @classmethod
    def setUpClass(cls) -> None:
        _env.qapp()

    def test_premultiplied_clipboard_picture_comes_back_unpremultiplied(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QImage, QPainter

        q = QImage(160, 120, QImage.Format.Format_ARGB32_Premultiplied)
        q.fill(Qt.GlobalColor.transparent)
        painter = QPainter(q)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(0, 0, 80, 120, QColor(200, 100, 50, 128))
        painter.fillRect(80, 0, 80, 60, QColor(30, 60, 240, 255))
        painter.fillRect(80, 60, 80, 60, QColor(250, 250, 250, 200))
        painter.end()
        result = load_qimage(q, "clipboard_kitty")
        out = self.assert_loaded(result)
        self.assertEqual(result.name, "Clipboard kitty")
        self.assertEqual(out.size, (160, 120))
        for point, want in (((20, 20), (200, 100, 50, 128)), ((120, 20), (30, 60, 240, 255)),
                            ((120, 100), (250, 250, 250, 200))):
            got = out.getpixel(point)
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - w), 2, f"{point}: {got} vs {want}")
        self.assertEqual(load_qimage(q).name, "My pet")

    def test_null_qimage(self) -> None:
        from PySide6.QtGui import QImage

        self.assert_fails(load_qimage, QImage())
        self.assert_fails(load_qimage, None)

    def test_tiny_and_huge_qimages(self) -> None:
        from PySide6.QtGui import QColor, QImage

        small = QImage(10, 8, QImage.Format.Format_RGB32)
        small.fill(QColor(9, 99, 199))
        result = load_qimage(small)
        self.assertTrue(result.upscaled)
        self.assertEqual(result.image.size, (260, 208))
        big = QImage(3000, 1000, QImage.Format.Format_RGB888)
        big.fill(QColor(1, 2, 3))
        result = load_qimage(big)
        self.assertTrue(result.downscaled)
        self.assertEqual(result.image.size, (2048, 683))
        self.assertEqual(result.image.getpixel((5, 5)), (1, 2, 3, 255))

    def test_qpixmap_works_too(self) -> None:
        from PySide6.QtGui import QColor, QPixmap

        pixmap = QPixmap(120, 100)
        pixmap.fill(QColor(255, 0, 0))
        self.assertEqual(load_qimage(pixmap).image.getpixel((5, 5)), (255, 0, 0, 255))


class Convert(_Base):
    @classmethod
    def setUpClass(cls) -> None:
        _env.qapp()

    def test_pil_to_qimage_is_an_independent_rgba8888_copy(self) -> None:
        from PySide6.QtGui import QImage

        img = Image.new("RGBA", (7, 5), (10, 20, 30, 40))
        img.putpixel((6, 4), (250, 1, 2, 3))
        q = convert.pil_to_qimage(img)
        self.assertEqual(q.format(), QImage.Format.Format_RGBA8888)
        self.assertEqual((q.width(), q.height()), (7, 5))
        img.paste((0, 0, 0, 0), (0, 0, 7, 5))
        del img
        gc.collect()
        colour = q.pixelColor(6, 4)
        self.assertEqual((colour.red(), colour.green(), colour.blue(), colour.alpha()), (250, 1, 2, 3))
        colour = q.pixelColor(0, 0)
        self.assertEqual((colour.red(), colour.green(), colour.blue(), colour.alpha()), (10, 20, 30, 40))

    def test_pil_to_qimage_any_mode(self) -> None:
        rgb = Image.new("RGB", (9, 3), (200, 100, 50))
        for img, want in (
            (rgb, (200, 100, 50, 255)),
            (rgb.convert("L"), (124, 124, 124, 255)),
            (Image.new("LA", (9, 3), (60, 90)), (60, 60, 60, 90)),
            (rgb.convert("P", palette=Image.Palette.ADAPTIVE), (200, 100, 50, 255)),
            (Image.new("1", (9, 3), 1), (255, 255, 255, 255)),
            (rgb.convert("CMYK"), (200, 100, 50, 255)),
            (Image.new("I;16", (9, 3), 65535), (255, 255, 255, 255)),
        ):
            with self.subTest(mode=img.mode):
                q = convert.pil_to_qimage(img)
                colour = q.pixelColor(4, 1)
                got = (colour.red(), colour.green(), colour.blue(), colour.alpha())
                for g, w in zip(got, want):
                    self.assertLessEqual(abs(g - w), 1, f"{img.mode}: {got} vs {want}")

    def test_round_trip_is_exact(self) -> None:
        arr = np.random.default_rng(5).integers(0, 256, (33, 47, 4), dtype=np.uint8)
        img = Image.fromarray(arr, "RGBA")
        back = convert.qimage_to_pil(convert.pil_to_qimage(img))
        self.assertEqual(back.mode, "RGBA")
        self.assertTrue(np.array_equal(np.asarray(back), arr))

    def test_qimage_to_pil_respects_row_padding(self) -> None:
        from PySide6.QtGui import QImage

        width, height, stride = 5, 3, 5 * 4 + 12
        rows = []
        for y in range(height):
            pixels = b"".join(bytes((x * 40, y * 80, 7, 255 - x)) for x in range(width))
            rows.append(pixels + b"\xee" * (stride - width * 4))
        buffer = b"".join(rows)
        q = QImage(buffer, width, height, stride, QImage.Format.Format_RGBA8888)
        self.assertEqual(q.bytesPerLine(), stride)
        out = convert.qimage_to_pil(q)
        self.assertEqual(out.size, (width, height))
        for y in range(height):
            for x in range(width):
                self.assertEqual(out.getpixel((x, y)), (x * 40, y * 80, 7, 255 - x))
        # Odd-width 3-byte rows are padded to 4 bytes by Qt itself.
        q = QImage(5, 3, QImage.Format.Format_RGB888)
        q.fill(0)
        q.setPixel(4, 2, 0xFF336699)
        self.assertGreater(q.bytesPerLine(), 15)
        out = convert.qimage_to_pil(q)
        self.assertEqual(out.getpixel((4, 2)), (0x33, 0x66, 0x99, 255))
        self.assertEqual(out.getpixel((0, 1)), (0, 0, 0, 255))

    def test_qimage_to_pil_other_formats(self) -> None:
        from PySide6.QtGui import QColor, QImage

        for fmt in (QImage.Format.Format_ARGB32, QImage.Format.Format_ARGB32_Premultiplied,
                    QImage.Format.Format_RGB32, QImage.Format.Format_RGBA64_Premultiplied,
                    QImage.Format.Format_Grayscale8, QImage.Format.Format_Grayscale16,
                    QImage.Format.Format_Indexed8, QImage.Format.Format_RGBA8888_Premultiplied):
            with self.subTest(fmt=fmt):
                q = QImage(6, 4, fmt)
                if fmt == QImage.Format.Format_Indexed8:
                    q.setColorTable([QColor(90, 90, 90).rgba()])
                    q.fill(0)
                else:
                    q.fill(QColor(90, 90, 90))
                out = convert.qimage_to_pil(q)
                self.assertEqual(out.mode, "RGBA")
                self.assertEqual(out.size, (6, 4))
                r, g, b, a = out.getpixel((3, 2))
                self.assertTrue(all(abs(c - 90) <= 1 for c in (r, g, b)), (r, g, b))
                self.assertEqual(a, 255)

    def test_qimage_to_pil_null(self) -> None:
        from PySide6.QtGui import QImage

        with self.assertRaises(ValueError):
            convert.qimage_to_pil(QImage())


if __name__ == "__main__":
    unittest.main()
