"""imaging.cutout (and imaging.model): every route on synthetic pictures.

The pictures are drawn here (no samples/ needed). Cartoons are drawn at 4x and
box-downsampled, so the exact coverage of every edge pixel is known and the
cut-out's edges can be compared with the truth on a dark desktop.
"""
from __future__ import annotations

import _env  # noqa: F401  (sys.path, offscreen Qt, temp PETMAKER_HOME)

import io
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from imaging import cutout, model, regions

SS = 4  # supersampling factor for anti-aliased drawing
TEAL = (0, 150, 150)
WHITE = (255, 255, 255)
INK = (45, 42, 50)
ORANGE = (245, 150, 60)


@dataclass
class Drawn:
    image: Image.Image  # what the user drops in
    coverage: np.ndarray  # float 0..1, how much of each pixel is character
    on_black: np.ndarray  # float RGB, the character alone over black (premultiplied)
    face: np.ndarray  # bool, the inside of the face (same colour as a white background)


def _ellipse(draw: ImageDraw.ImageDraw, box, fill, outline=None, width=0) -> None:
    draw.ellipse([v * SS for v in box], fill=fill, outline=outline, width=width * SS)


def _cartoon_layers(size: tuple[int, int], fill_value):
    """Draw the character with every part coloured by ``fill_value(part)``."""
    w, h = size
    big = Image.new("RGB", (w * SS, h * SS), (0, 0, 0))
    d = ImageDraw.Draw(big)
    cx = w / 2
    # Feet, body, arms, head (white face in a dark outline), ears, eyes, mouth.
    for fx in (cx - 45, cx + 15):
        _ellipse(d, (fx, h - 70, fx + 34, h - 44), fill_value("body"), fill_value("ink"), 3)
    _ellipse(d, (cx - 80, h * 0.45, cx + 80, h - 55), fill_value("body"), fill_value("ink"), 4)
    for ax in (cx - 105, cx + 75):
        _ellipse(d, (ax, h * 0.55, ax + 30, h * 0.55 + 60), fill_value("body"), fill_value("ink"), 3)
    for ex in (-1, 1):
        tri = [(cx + ex * 30, 70), (cx + ex * 85, 25), (cx + ex * 80, 110)]
        d.polygon([(x * SS, y * SS) for x, y in tri], fill=fill_value("body"), outline=fill_value("ink"),
                  width=3 * SS)
    head = (cx - 85, 50, cx + 85, h * 0.5 + 10)
    _ellipse(d, head, fill_value("face"), fill_value("ink"), 4)
    for ex in (-1, 1):
        _ellipse(d, (cx + ex * 32 - 9, 105, cx + ex * 32 + 9, 127), fill_value("ink"))
    d.arc([v * SS for v in (cx - 22, 120, cx + 22, 155)], 20, 160, fill=fill_value("ink"), width=3 * SS)
    return big, head


def draw_cartoon(background: tuple[int, int, int], size: tuple[int, int] = (360, 400)) -> Drawn:
    colors = {"ink": INK, "body": ORANGE, "face": WHITE}
    art, head = _cartoon_layers(size, lambda part: colors[part])
    sil, _ = _cartoon_layers(size, lambda part: (255, 255, 255))
    sil_l = sil.convert("L")
    bg = Image.new("RGB", art.size, background)
    picture = Image.composite(art, bg, sil_l).reduce(SS)
    coverage = np.asarray(sil_l.reduce(SS), dtype=np.float32) / 255.0
    on_black = np.asarray(Image.composite(art, Image.new("RGB", art.size), sil_l).reduce(SS), dtype=np.float32)
    # The face interior: the head ellipse shrunk well inside its outline, minus eyes and mouth.
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]] + 0.5
    x0, y0, x1, y1 = head
    ecx, ecy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - 10, (y1 - y0) / 2 - 10
    inside = ((xx - ecx) / rx) ** 2 + ((yy - ecy) / ry) ** 2 <= 1.0
    white = np.all(np.asarray(picture) >= 250, axis=2)
    return Drawn(picture, coverage, on_black, inside & white)


def draw_transparent_sticker(size: tuple[int, int] = (300, 260)) -> tuple[Image.Image, np.ndarray]:
    """An RGBA blob with soft edges, plus faint dust and a few stray dots."""
    w, h = size
    big = Image.new("L", (w * SS, h * SS), 0)
    d = ImageDraw.Draw(big)
    d.ellipse([60 * SS, 40 * SS, 240 * SS, 220 * SS], fill=255)
    d.ellipse([170 * SS, 20 * SS, 260 * SS, 110 * SS], fill=255)
    alpha = np.asarray(big.reduce(SS)).copy()
    shape = alpha >= 128
    rng = np.random.default_rng(5)
    dust = (rng.random((h, w)) < 0.2) & (alpha == 0)
    alpha[dust] = rng.integers(1, 16, size=int(dust.sum()))  # invisible haze
    for x, y in ((10, 10), (280, 240), (20, 200)):
        alpha[y : y + 2, x : x + 2] = 255  # stray dots far from the shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[...] = (120, 200, 90)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA"), shape


def _smooth_noise(rng: np.random.Generator, h: int, w: int, scale: int) -> np.ndarray:
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)


def draw_photo(size: tuple[int, int] = (640, 480), seed: int = 0) -> tuple[Image.Image, np.ndarray]:
    """A shaded ball on a wooden table in front of a wall, with sensor noise."""
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    table_y = 0.62 * h
    t = (yy / table_y)[..., None]
    wall = (1 - t) * np.array([205, 200, 188]) + t * np.array([170, 165, 155])
    wall = wall + 18 * (_smooth_noise(rng, h, w, 40)[..., None] - 0.5)
    grain = 0.5 + 0.5 * np.sin(xx / 7.0 + 6 * _smooth_noise(rng, h, w, 25))
    wood = np.array([120, 80, 50]) + 30 * grain[..., None] * np.array([1.0, 0.8, 0.6])
    wood = wood * (0.85 + 0.15 * ((yy - table_y) / (h - table_y)))[..., None]
    rgb = np.where((yy >= table_y)[..., None], wood, wall)

    r = 0.21 * h
    cx, cy = 0.5 * w, table_y + 0.12 * h - r
    # Soft contact shadow on the table.
    shadow = np.exp(-(((xx - cx) / (1.3 * r)) ** 2 + ((yy - (cy + r)) / (0.25 * r)) ** 2))
    rgb = rgb * (1 - 0.55 * shadow[..., None])

    sub = 4  # supersample the ball's silhouette
    ys = (yy[..., None] + (np.arange(sub) + 0.5) / sub - 0.5)
    xs = (xx[..., None] + (np.arange(sub) + 0.5) / sub - 0.5)
    cover = np.zeros((h, w), dtype=np.float32)
    for oy in range(sub):
        for ox in range(sub):
            cover += ((xs[..., ox] - cx + 0.5) ** 2 + (ys[..., oy] - cy + 0.5) ** 2) <= r * r
    cover /= sub * sub
    dx, dy = (xx - cx) / r, (yy - cy) / r
    dz = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
    light = np.array([-0.5, -0.6, 0.62])
    light /= np.linalg.norm(light)
    lambert = np.clip(dx * light[0] + dy * light[1] + dz * light[2], 0, 1)
    spec = lambert ** 40
    ball = np.array([200, 40, 45]) * (0.25 + 0.75 * lambert)[..., None] + 230 * spec[..., None]
    rgb = rgb * (1 - cover[..., None]) + ball * cover[..., None]
    rgb = rgb + rng.normal(0, 3.0, rgb.shape)
    img = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), "RGB")
    return img, cover >= 0.5


def draw_noise(size: tuple[int, int] = (512, 512), seed: int = 3) -> Image.Image:
    """A busy texture with no subject at all."""
    w, h = size
    rng = np.random.default_rng(seed)
    layers = [_smooth_noise(rng, h, w, s) for s in (3, 9, 27)]
    rgb = np.dstack([0.5 * layers[i % 3] + 0.3 * layers[(i + 1) % 3] + 0.2 * rng.random((h, w)) for i in range(3)])
    return Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), "RGB")


def draw_all_subject(size: tuple[int, int] = (480, 480)) -> Image.Image:
    """A close-up: a shaded orange sphere much bigger than the frame (no background shows)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 1.6 * max(w, h)
    dx, dy = (xx - 0.5 * w) / r, (yy - 0.55 * h) / r
    dz = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
    light = np.array([-0.4, -0.5, 0.77])
    lambert = np.clip(dx * light[0] + dy * light[1] + dz * light[2], 0, 1)
    rng = np.random.default_rng(2)
    fur = 25 * (_smooth_noise(rng, h, w, 4) - 0.5)
    rgb = np.array([235, 140, 60]) * (0.35 + 0.65 * lambert)[..., None] + fur[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def draw_studio(size: tuple[int, int] = (800, 600), vignette: float = 60.0) -> tuple[Image.Image, np.ndarray]:
    """The ball in front of a plain studio wall with strong vignetting."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    wall = np.array([210, 215, 225], np.float32) - vignette * r2[..., None] / 2
    photo, truth = draw_photo(size=size, seed=2)
    soft = np.asarray(
        Image.fromarray(truth.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(0.7)), np.float32
    )[..., None] / 255.0
    rng = np.random.default_rng(4)
    arr = np.asarray(photo, np.float32) * soft + wall * (1 - soft) + rng.normal(0, 2.5, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), truth


def draw_pastel(size: tuple[int, int] = (480, 520)) -> tuple[Image.Image, np.ndarray]:
    """A pale pink blob without an outline, shaded, with a soft white shine near
    its top-left edge, on pale blue: the body is only ~30 colour units from the
    background. Returns (picture, coverage 0..1)."""
    w, h = size
    s = 3
    big = Image.new("RGB", (w * s, h * s), (230, 240, 250))
    body = Image.new("L", big.size, 0)
    ImageDraw.Draw(body).ellipse((90 * s, 110 * s, 390 * s, 450 * s), fill=255)
    yy = np.linspace(0, 1, big.size[1], dtype=np.float32)[:, None, None]
    shade = np.array([252, 220, 228], np.float32) - 28 * yy * np.array([0.2, 1, 0.8], np.float32)
    shade = np.broadcast_to(shade, (big.size[1], big.size[0], 3))
    shine = Image.new("L", big.size, 0)
    ImageDraw.Draw(shine).ellipse((120 * s, 140 * s, 250 * s, 240 * s), fill=255)
    glow = np.asarray(shine.filter(ImageFilter.GaussianBlur(14 * s)), np.float32)[..., None] / 255
    shade = shade * (1 - glow) + 255 * glow
    m = np.asarray(body, np.float32)[..., None] / 255
    out = np.asarray(big, np.float32) * (1 - m) + shade * m
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
    coverage = np.asarray(body.resize(size, Image.Resampling.BOX), np.float32) / 255
    return img, coverage


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def composite(cut: Image.Image, backdrop: tuple[int, int, int]) -> np.ndarray:
    arr = np.asarray(cut, dtype=np.float32)
    a = arr[..., 3:4] / 255.0
    return arr[..., :3] * a + np.array(backdrop, dtype=np.float32) * (1 - a)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def border_pixels(arr: np.ndarray) -> np.ndarray:
    return np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])


def model_ready() -> bool:
    return model.get_segmenter().available


# --------------------------------------------------------------------------- tests


class CommonChecks:
    def assert_clean(self, result: cutout.CutoutResult, source: Image.Image) -> None:
        test: unittest.TestCase = self  # type: ignore[assignment]
        test.assertEqual(result.image.mode, "RGBA")
        test.assertEqual(result.image.size, source.size)
        test.assertEqual(result.mask.dtype, np.uint8)
        test.assertEqual(result.mask.shape, (source.height, source.width))
        np.testing.assert_array_equal(np.asarray(result.image)[..., 3], result.mask)
        faint = (result.mask > 0) & (result.mask < cutout.ALPHA_FLOOR)
        test.assertFalse(faint.any(), "invisible but clickable haze left behind")
        on = result.mask > 0
        if on.any():
            _, found = regions.label(on)
            biggest = max(r.area for r in found)
            tiny = [r for r in found if r.area < 16 and r.area < 0.01 * biggest]
            test.assertEqual(tiny, [], "isolated specks left behind")
        test.assertAlmostEqual(result.kept_fraction, float((result.mask >= 128).mean()), places=6)


class TransparencyTests(CommonChecks, unittest.TestCase):
    def test_keeps_shape_and_drops_dust(self) -> None:
        img, shape = draw_transparent_sticker()
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "transparency")
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(iou(result.mask >= 128, shape), 0.99)
        far = ~regions.dilate(shape, 3)
        self.assertEqual(int(result.mask[far].max()), 0, "dust or stray dots survived")
        # RGB of the kept part is untouched.
        np.testing.assert_array_equal(np.asarray(result.image)[shape][:, :3], np.asarray(img)[shape][:, :3])


class PlainBackgroundTests(CommonChecks, unittest.TestCase):
    def test_cartoon_on_teal(self) -> None:
        drawn = draw_cartoon(TEAL)
        result = cutout.cut_out(drawn.image)
        self.assert_clean(result, drawn.image)
        self.assertEqual(result.method, "plain-background")
        self.assertTrue(result.looks_ok, result.problem)
        alpha = result.mask
        self.assertEqual(int(border_pixels(alpha).max()), 0, "background left on the picture's edge")
        # All the background is gone, not just the edge.
        outside = drawn.coverage == 0
        self.assertEqual(int(alpha[outside].max()), 0)
        # The character is solid, including the white face.
        solid = drawn.coverage == 1
        self.assertGreaterEqual(int(alpha[solid].min()), 250)
        self.assertTrue((alpha[drawn.face] == 255).all())
        self.assertGreater(iou(alpha >= 128, drawn.coverage >= 0.5), 0.99)
        # On a dark desktop the edge looks like the truth: no teal fringe.
        edge = (drawn.coverage > 0) & (drawn.coverage < 1)
        shown = composite(result.image, (0, 0, 0))
        err = np.abs(shown - drawn.on_black)[edge]
        self.assertLess(float(err.mean()), 8.0)
        self.assertLess(float(np.percentile(err, 99)), 45.0)
        # Teal shows as green+blue well above red; the dark outline has none of that.
        tint = (shown[..., 1] + shown[..., 2]) / 2 - shown[..., 0]
        truth_tint = (drawn.on_black[..., 1] + drawn.on_black[..., 2]) / 2 - drawn.on_black[..., 0]
        self.assertLess(float((tint - truth_tint)[edge].max()), 30.0, "teal fringe on the edge")

    def test_cartoon_jpeg_on_white(self) -> None:
        drawn = draw_cartoon(WHITE)
        img = jpeg(drawn.image, quality=70)
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "plain-background")
        self.assertTrue(result.looks_ok, result.problem)
        alpha = result.mask
        near = regions.dilate(drawn.coverage > 0, 2)
        self.assertEqual(int(alpha[~near].max()), 0, "speckles left in the background")
        self.assertEqual(int(border_pixels(alpha).max()), 0)
        # The white face is the same colour as the background and must survive.
        self.assertGreater(float((alpha[drawn.face] == 255).mean()), 0.995)
        self.assertGreater(iou(alpha >= 128, drawn.coverage >= 0.5), 0.98)
        # Light JPEG ringing next to the outline must not look like a white halo on dark.
        edge = (drawn.coverage > 0) & (drawn.coverage < 1)
        shown = composite(result.image, (0, 0, 0))
        self.assertLess(float(np.abs(shown - drawn.on_black)[edge].mean()), 14.0)

    def test_pastel_character_close_to_the_background_colour(self) -> None:
        # Widening the fill for JPEG noise once ate the shiny top of a pale pink
        # character on pale blue (samples/tricky/rotated_exif.jpg).
        img, coverage = draw_pastel()
        img = jpeg(img, quality=85)
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertTrue(result.looks_ok, result.problem)
        kept = result.mask >= 128
        self.assertGreater(float(kept[coverage == 1].mean()), 0.985, "part of the character was cut away")
        self.assertGreater(iou(kept, coverage >= 0.5), 0.98)

    def test_cartoon_on_sky_gradient(self) -> None:
        drawn = draw_cartoon(WHITE)
        h = drawn.coverage.shape[0]
        t = np.linspace(0.0, 1.0, h)[:, None, None]
        sky = (1 - t) * np.array([90, 150, 230]) + t * np.array([235, 245, 255])
        art = drawn.on_black + (1 - drawn.coverage[..., None]) * sky
        img = jpeg(Image.fromarray(np.clip(art + 0.5, 0, 255).astype(np.uint8)), quality=75)
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "plain-background")
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(iou(result.mask >= 128, drawn.coverage >= 0.5), 0.98)
        self.assertEqual(int(result.mask[~regions.dilate(drawn.coverage > 0, 2)].max()), 0)
        self.assertGreater(float((result.mask[drawn.face] == 255).mean()), 0.995)

    def test_studio_photo_with_vignette(self) -> None:
        # The wall is 30 levels darker in the corners: one flat colour cannot describe it.
        img, truth = draw_studio()
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertIn(result.method, ("plain-background", "ai"))
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(iou(result.mask >= 128, truth), 0.97)

    def test_white_face_touching_the_edge_of_a_cut_off_picture(self) -> None:
        # The flood only removes background connected to the picture's edge.
        img = Image.new("RGB", (200, 200), WHITE)
        d = ImageDraw.Draw(img)
        d.ellipse((40, 40, 160, 160), fill=WHITE, outline=INK, width=5)
        result = cutout.cut_out(img)
        self.assertEqual(result.method, "plain-background")
        self.assertEqual(int(result.mask[100, 100]), 255)
        self.assertEqual(int(result.mask[10, 10]), 0)


@unittest.skipUnless(model_ready(), "the AI model is not available")
class AiTests(CommonChecks, unittest.TestCase):
    def test_photo_of_ball_on_table(self) -> None:
        img, truth = draw_photo()
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "ai")
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(iou(result.mask >= 128, truth), 0.8)
        self.assertEqual(int(border_pixels(result.mask)[: img.width].max()), 0)  # top row is clear

    def test_outline_gap_does_not_lose_the_face(self) -> None:
        # A gap in the head's outline lets the fill leak into the white face;
        # the AI sees the face as part of the character and gives it back.
        drawn = draw_cartoon(WHITE)
        img = drawn.image.copy()
        ImageDraw.Draw(img).rectangle((88, 118, 102, 128), fill=WHITE)
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "plain-background")
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(float((result.mask[drawn.face] == 255).mean()), 0.99)

    def test_spotlight_behind_the_subject(self) -> None:
        # The edge is one plain colour, but a bright spotlight behind the ball is
        # not; the colour fill keeps it, the AI knows better.
        w, h = 640, 480
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        spot = np.clip(1.2 - np.hypot(xx - 320, yy - 240) / 180, 0, 1)
        wall = np.array([70, 80, 110], np.float32) + spot[..., None] * np.array([150, 140, 110])
        photo, truth = draw_photo(size=(w, h), seed=5)
        soft = np.asarray(Image.fromarray(truth.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(0.7)),
                          np.float32)[..., None] / 255.0
        arr = np.asarray(photo, np.float32) * soft + wall * (1 - soft)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "ai")
        self.assertTrue(result.looks_ok, result.problem)
        self.assertGreater(iou(result.mask >= 128, truth), 0.9)

    def test_parts_cut_off_by_a_background_coloured_outline_stay(self) -> None:
        # The ink outline is the background colour: arms and feet become
        # separate pieces, but they clearly belong to the character.
        drawn = draw_cartoon((40, 40, 40))
        result = cutout.cut_out(drawn.image)
        self.assert_clean(result, drawn.image)
        self.assertTrue(result.looks_ok, result.problem)
        for x, y in ((90, 250), (270, 250), (152, 343), (212, 343)):  # arms, feet
            self.assertGreaterEqual(int(result.mask[y, x]), 128, f"lost the part at {(x, y)}")
        self.assertGreater(iou(result.mask >= 128, drawn.coverage >= 0.5), 0.85)

    def test_noise_has_no_subject(self) -> None:
        img = draw_noise()
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertFalse(result.looks_ok)
        self.assertIsNotNone(result.problem)

    def test_subject_fills_the_frame(self) -> None:
        img = draw_all_subject()
        result = cutout.cut_out(img)
        self.assert_clean(result, img)
        self.assertFalse(result.looks_ok)
        self.assertEqual(result.problem, "too-much")

    def test_big_photo_is_fast(self) -> None:
        img, truth = draw_photo(size=(2048, 1536), seed=1)
        cutout.cut_out(img.resize((320, 240)))  # model warm-up, as the app does at start
        started = time.perf_counter()
        result = cutout.cut_out(img)
        elapsed = time.perf_counter() - started
        self.assertEqual(result.image.size, img.size)
        self.assertEqual(result.method, "ai")
        self.assertGreater(iou(result.mask >= 128, truth), 0.8)
        self.assertLess(elapsed, 3.0, f"cut-out took {elapsed:.2f} s")


class FallbackTests(CommonChecks, unittest.TestCase):
    def setUp(self) -> None:
        self.broken = model.Segmenter(Path(_env.ROOT) / "assets" / "models" / "missing-model.onnx")
        with self.assertLogs("imaging.model", level="WARNING"):
            self.assertFalse(self.broken.load())  # logs once, never raises

    def test_bogus_model_is_unavailable(self) -> None:
        self.assertFalse(self.broken.available)
        with self.assertRaises(RuntimeError):
            self.broken.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    def test_photo_without_model_falls_back(self) -> None:
        img, _truth = draw_photo()
        result = cutout.cut_out(img, segmenter=self.broken)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "fallback")
        # The colour fill cannot take the table away; it must say so honestly.
        self.assertFalse(result.looks_ok)
        self.assertEqual(result.problem, "too-much")

    def test_singleton_without_model_falls_back(self) -> None:
        img, _truth = draw_photo(size=(320, 240))
        with mock.patch.object(model, "get_segmenter", return_value=self.broken):
            result = cutout.cut_out(img)
        self.assertEqual(result.method, "fallback")

    def test_failing_model_falls_back(self) -> None:
        img, _truth = draw_photo(size=(320, 240))
        failing = mock.Mock(spec=model.Segmenter)
        failing.available = True
        failing.predict.side_effect = RuntimeError("boom")
        failing.predict_with_confidence.side_effect = RuntimeError("boom")
        with self.assertLogs("imaging.cutout", level="WARNING"):
            result = cutout.cut_out(img, segmenter=failing)
        self.assert_clean(result, img)
        self.assertEqual(result.method, "fallback")

    def test_cartoon_without_model_still_plain(self) -> None:
        drawn = draw_cartoon(TEAL)
        result = cutout.cut_out(drawn.image, segmenter=self.broken)
        self.assertEqual(result.method, "plain-background")
        self.assertTrue(result.looks_ok)


class CreaseRepairTests(unittest.TestCase):
    def test_closes_shaded_slit_but_not_a_real_gap(self) -> None:
        brown, orange, shaded = (110, 70, 45), (220, 150, 80), (190, 125, 68)
        rgb = np.zeros((120, 120, 3), np.uint8)
        rgb[...] = brown
        sal = np.zeros((120, 120), np.float32)
        body, arm = (slice(20, 100), slice(20, 60)), (slice(20, 100), slice(65, 90))
        for part in (body, arm):
            rgb[part] = orange
            sal[part] = 0.95
        # Between them: a shaded crease above, a real gap (table showing) below.
        rgb[20:80, 60:65] = shaded
        sal[20:80, 60:65] = 0.3
        sal[80:100, 60:65] = 0.25  # unsure along the gap's sides ...
        sal[80:100, 61:64] = 0.02  # ... sure in its middle, where the table shows
        main = sal >= 0.5
        fixed = cutout._repair_creases(main, sal, rgb)
        self.assertTrue(fixed[20:80, 60:65].all(), "the crease stayed open")
        self.assertFalse(fixed[82:98, 60:65].any(), "the real gap was closed")
        np.testing.assert_array_equal(fixed & main, main)


class VerdictTests(unittest.TestCase):
    def _verdict(self, alpha: np.ndarray) -> tuple[bool, str | None]:
        img = Image.new("RGB", (alpha.shape[1], alpha.shape[0]), (90, 90, 90))
        result = cutout._finish(cutout._Picture(np.asarray(img.convert("RGBA")).copy()), alpha, np.asarray(img), "ai")
        return result.looks_ok, result.problem

    def test_verdicts(self) -> None:
        alpha = np.zeros((200, 200), dtype=np.uint8)
        self.assertEqual(self._verdict(alpha), (False, "too-little"))
        tiny = alpha.copy()
        tiny[90:100, 90:100] = 255
        self.assertEqual(self._verdict(tiny), (False, "too-little"))
        good = alpha.copy()
        good[50:200, 60:140] = 255  # standing on the bottom edge is fine
        self.assertEqual(self._verdict(good), (True, None))
        self.assertEqual(self._verdict(np.full((200, 200), 255, np.uint8)), (False, "too-much"))
        sides = alpha.copy()
        sides[0:120, :] = 255  # covers the whole top and both sides
        self.assertEqual(self._verdict(sides), (False, "too-much"))
        scattered = alpha.copy()
        for i in range(4):
            for j in range(4):
                scattered[20 + 45 * i : 50 + 45 * i, 20 + 45 * j : 50 + 45 * j] = 255
        self.assertEqual(self._verdict(scattered), (False, "scattered"))


class AlphaHelpersTests(unittest.TestCase):
    def test_clean_alpha_floor(self) -> None:
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
        out = np.asarray(cutout.clean_alpha(Image.fromarray(arr, "RGBA")))
        a = out[..., 3]
        self.assertFalse(((a > 0) & (a < 24)).any())
        keep = arr[..., 3] >= 24
        np.testing.assert_array_equal(a[keep], arr[..., 3][keep])
        self.assertTrue((a[~keep] == 0).all())
        np.testing.assert_array_equal(out[..., :3], arr[..., :3])
        custom = np.asarray(cutout.clean_alpha(Image.fromarray(arr, "RGBA"), floor=100))[..., 3]
        self.assertFalse(((custom > 0) & (custom < 100)).any())

    def test_clean_alpha_rgb_input(self) -> None:
        out = cutout.clean_alpha(Image.new("RGB", (4, 4), (1, 2, 3)))
        self.assertEqual(out.mode, "RGBA")
        self.assertTrue((np.asarray(out)[..., 3] == 255).all())

    def test_apply_mask_is_exact(self) -> None:
        rng = np.random.default_rng(1)
        rgb = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
        mask = rng.integers(0, 256, size=(30, 40), dtype=np.uint8)
        img = Image.fromarray(np.dstack([rgb, np.zeros_like(mask)]), "RGBA")
        out = cutout.apply_mask(img, mask)
        self.assertEqual(out.mode, "RGBA")
        arr = np.asarray(out)
        np.testing.assert_array_equal(arr[..., 3], mask)
        np.testing.assert_array_equal(arr[..., :3], rgb)  # even where the old alpha was 0
        self.assertTrue((np.asarray(img)[..., 3] == 0).all(), "the input must not change")
        out_rgb = cutout.apply_mask(Image.fromarray(rgb, "RGB"), mask > 127)
        np.testing.assert_array_equal(np.asarray(out_rgb)[..., 3], np.where(mask > 127, 255, 0))


class FriendlyFailureTests(unittest.TestCase):
    def test_unexpected_failure_is_friendly(self) -> None:
        from appinfo import FriendlyError

        img = Image.new("RGB", (50, 50), (10, 200, 10))
        with mock.patch.object(cutout, "_cut_out", side_effect=ValueError("internal")):
            with self.assertRaises(FriendlyError) as ctx, self.assertLogs("imaging.cutout", level="ERROR"):
                cutout.cut_out(img)
        message = ctx.exception.message.lower()
        for word in ("error", "exception", "alpha", "file", "decode"):
            self.assertNotIn(word, message)

    def test_tiny_and_flat_pictures_do_not_crash(self) -> None:
        for img in (
            Image.new("RGB", (1, 1), (0, 0, 0)),
            Image.new("RGB", (3, 70), (200, 0, 0)),
            Image.new("RGBA", (40, 40), (0, 0, 0, 0)),
            Image.new("L", (40, 30), 128),
        ):
            with self.subTest(size=img.size, mode=img.mode):
                result = cutout.cut_out(img)
                self.assertEqual(result.image.size, img.size)
                self.assertFalse(result.looks_ok)


if __name__ == "__main__":
    unittest.main()
