"""Feet detection (imaging.anchor) and the pixel-art look (imaging.pixelate)."""
from __future__ import annotations

import _env  # noqa: F401  (project root on sys.path, offscreen Qt, temp data folder)

import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from imaging.anchor import Anchor, find_anchor, trim
from imaging.pixelate import pixelate

BODY = (214, 140, 96, 255)
LUMA = np.array([0.299, 0.587, 0.114])


def canvas(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def centre_of_mass_x(img: Image.Image) -> float:
    solid = np.asarray(img.getchannel("A")) >= 128
    return float(np.nonzero(solid)[1].mean())


def opaque_colors(img: Image.Image) -> set[tuple[int, int, int]]:
    arr = np.asarray(img.convert("RGBA"))
    return {tuple(int(v) for v in px[:3]) for px in arr[arr[..., 3] > 0]}


def soft_edges(img: Image.Image, radius: float, edge_color: tuple[int, int, int]) -> Image.Image:
    """Feather the edges like a real cutout: soft alpha, the figure's colour in the
    half-visible pixels, and black under the fully transparent ones."""
    flat = Image.new("RGBA", img.size, (*edge_color, 255))
    flat.alpha_composite(img)
    arr = np.asarray(flat).copy()
    arr[..., 3] = np.asarray(img.getchannel("A").filter(ImageFilter.GaussianBlur(radius)))
    arr[arr[..., 3] == 0, :3] = 0
    return Image.fromarray(arr, "RGBA")


def critter(eye_w: int = 18, eye_h: int = 26) -> Image.Image:
    """A 600x700 pink blob with two small dark eyes, a leaf and soft edges."""
    img, d = canvas(600, 700)
    d.ellipse([40, 120, 560, 690], fill=(255, 204, 214, 255))
    d.ellipse([70, 160, 300, 400], fill=(255, 226, 232, 255))           # soft highlight
    d.ellipse([250, 40, 350, 130], fill=(110, 186, 92, 255))            # leaf
    for cx in (220, 380):
        d.ellipse([cx - eye_w // 2, 380 - eye_h // 2, cx + eye_w // 2, 380 + eye_h // 2], fill=(52, 34, 44, 255))
    return soft_edges(img, 1.5, (255, 204, 214))


class FindAnchorTests(unittest.TestCase):
    def test_two_legs_stand_between_them(self) -> None:
        img, d = canvas(200, 240)
        d.ellipse([40, 20, 160, 170], fill=BODY)
        d.rectangle([60, 150, 80, 220], fill=BODY)
        d.rectangle([120, 150, 140, 220], fill=BODY)
        anchor = find_anchor(img)
        self.assertIsInstance(anchor, Anchor)
        self.assertEqual(anchor.bbox, (40, 20, 160, 220))
        self.assertEqual(anchor.foot_y, 220)
        self.assertAlmostEqual(anchor.foot_x, 100.0, delta=1.0)
        self.assertEqual(img.getpixel((round(anchor.foot_x), 220))[3], 0, "the point between the legs is empty")

    def test_symmetric_figure_is_centred(self) -> None:
        img, d = canvas(301, 200)
        d.ellipse([50, 10, 250, 190], fill=BODY)
        anchor = find_anchor(img)
        self.assertAlmostEqual(anchor.foot_x, 150.0, delta=0.5)
        self.assertEqual(anchor.foot_y, 190)

    def test_long_tail_on_one_side_stays_balanced(self) -> None:
        img, d = canvas(400, 240)
        d.ellipse([20, 20, 140, 220], fill=BODY)            # body, centre x = 80
        d.rectangle([130, 206, 380, 220], fill=BODY)        # a long tail lying on the floor
        anchor = find_anchor(img)
        band_middle = (53 + 380) / 2                        # what a naive "middle of the bottom" would give
        self.assertLess(anchor.foot_x, 140, "the feet stay under the body")
        self.assertLess(abs(anchor.foot_x - centre_of_mass_x(img)), 12)
        self.assertLess(anchor.foot_x, band_middle - 60)
        self.assertEqual(anchor.foot_y, 220)

    def test_single_post_blends_toward_the_centre_of_mass(self) -> None:
        img, d = canvas(200, 260)
        d.ellipse([40, 20, 160, 140], fill=BODY)
        d.rectangle([140, 110, 145, 240], fill=BODY)        # one thin, off-centre post
        anchor = find_anchor(img)
        self.assertLess(abs(anchor.foot_x - centre_of_mass_x(img)), 5)
        self.assertEqual(anchor.foot_y, 240)

    def test_ordinary_feet_are_not_pulled(self) -> None:
        img, d = canvas(220, 240)
        d.ellipse([20, 20, 200, 200], fill=BODY)
        d.ellipse([70, 180, 110, 230], fill=BODY)           # feet a little left of the body's middle
        d.ellipse([120, 180, 160, 230], fill=BODY)
        anchor = find_anchor(img)
        self.assertAlmostEqual(anchor.foot_x, 115.0, delta=1.0)

    def test_faint_pixels_do_not_count(self) -> None:
        img, d = canvas(200, 200)
        d.rectangle([50, 50, 150, 150], fill=BODY)
        d.rectangle([0, 160, 199, 199], fill=(0, 0, 0, 60))  # a faint shadow below
        anchor = find_anchor(img)
        self.assertEqual(anchor.bbox, (50, 50, 150, 150))
        self.assertEqual(anchor.foot_y, 150)

    def test_nothing_opaque_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_anchor(Image.new("RGBA", (50, 40), (255, 0, 0, 0)))
        with self.assertRaises(ValueError):
            find_anchor(Image.new("RGBA", (50, 40), (255, 0, 0, 100)))

    def test_picture_without_transparency_is_all_figure(self) -> None:
        anchor = find_anchor(Image.new("RGB", (60, 40), (10, 20, 30)))
        self.assertEqual(anchor.bbox, (0, 0, 59, 39))
        self.assertEqual(anchor.foot_y, 39)
        self.assertAlmostEqual(anchor.foot_x, 29.5)

    @unittest.skipUnless((_env.SAMPLES / "01_transparent_pet.png").exists(), "samples not generated")
    def test_sample_pet_stands_on_its_feet(self) -> None:
        img = Image.open(_env.SAMPLES / "01_transparent_pet.png")
        anchor = find_anchor(img)
        self.assertGreater(anchor.foot_y, img.height - 40)
        self.assertAlmostEqual(anchor.foot_x, 300.0, delta=6.0)


class TrimTests(unittest.TestCase):
    def test_crops_to_visible_pixels_plus_pad(self) -> None:
        img, d = canvas(100, 80)
        d.rectangle([30, 20, 39, 29], fill=BODY)
        img.putpixel((70, 60), (255, 255, 255, 1))           # barely visible still counts
        out = trim(img, pad=2)
        self.assertEqual(out.size, (71 - 30 + 4, 61 - 20 + 4))
        self.assertEqual(out.getpixel((2, 2)), BODY)
        self.assertEqual(out.getpixel((out.width - 3, out.height - 3)), (255, 255, 255, 1))

    def test_pad_is_clamped_to_the_picture(self) -> None:
        img, d = canvas(50, 40)
        d.rectangle([0, 5, 20, 39], fill=BODY)
        out = trim(img, pad=10)
        self.assertEqual(out.size, (31, 40))

    def test_pad_zero_is_tight(self) -> None:
        img, d = canvas(50, 40)
        d.rectangle([10, 12, 19, 15], fill=BODY)
        self.assertEqual(trim(img, pad=0).size, (10, 4))

    def test_fully_transparent_gives_1x1(self) -> None:
        out = trim(Image.new("RGBA", (30, 30), (9, 9, 9, 0)))
        self.assertEqual(out.size, (1, 1))
        self.assertEqual(out.getpixel((0, 0))[3], 0)

    def test_returns_a_new_image(self) -> None:
        img = Image.new("RGBA", (20, 20), BODY)
        out = trim(img)
        self.assertIsNot(out, img)
        out.putpixel((0, 0), (0, 0, 0, 0))
        self.assertEqual(img.getpixel((0, 0)), BODY)


class PixelateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.figure = critter()

    def test_height_matches_the_grid(self) -> None:
        fig_w, fig_h = 520, 650   # the solid part of the critter, roughly
        for grid in (24, 32, 48):
            plain = pixelate(self.figure, grid, outline=False)
            self.assertEqual(plain.height, grid)
            self.assertLessEqual(abs(plain.width - grid * fig_w / fig_h), 1.5)
            outlined = pixelate(self.figure, grid)
            self.assertEqual(outlined.size, (plain.width + 2, grid + 2))
            self.assertEqual(outlined.mode, "RGBA")

    def test_alpha_is_hard(self) -> None:
        for outline in (False, True):
            alpha = np.asarray(pixelate(self.figure, 32, outline=outline).getchannel("A"))
            self.assertTrue(set(np.unique(alpha).tolist()) <= {0, 255})
            self.assertTrue((alpha == 255).any())

    def test_colour_count_is_limited(self) -> None:
        img, d = canvas(400, 400)
        for i in range(40):        # a busy rainbow of 40 hues and shades
            hue = Image.new("HSV", (1, 1), (i * 6, 200 + (i % 3) * 20, 120 + (i % 5) * 30)).convert("RGB").getpixel((0, 0))
            d.rectangle([(i % 8) * 50, (i // 8) * 80, (i % 8) * 50 + 49, (i // 8) * 80 + 79], fill=(*hue, 255))
        self.assertGreater(len(opaque_colors(img)), 30)
        for colors in (24, 8, 4):
            self.assertLessEqual(len(opaque_colors(pixelate(img, 48, colors, outline=False))), colors)
            self.assertLessEqual(len(opaque_colors(pixelate(img, 48, colors))), colors + 1)

    def test_deterministic(self) -> None:
        first = pixelate(self.figure, 32)
        second = pixelate(self.figure.copy(), 32)
        self.assertEqual(first.tobytes(), second.tobytes())

    def test_small_dark_eyes_survive_at_grid_32(self) -> None:
        art = pixelate(self.figure, 32, outline=False)
        arr = np.asarray(art).astype(float)
        luma = arr[..., :3] @ LUMA
        x0, y0, x1, y1 = self.figure.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
        cell = (y1 - y0) / 32
        for eye_x in (220, 380):
            ax, ay = (eye_x - x0) / cell, (380 - y0) / cell
            window = luma[int(ay) - 1 : int(ay) + 2, int(ax) - 1 : int(ax) + 2]
            alpha = arr[int(ay) - 1 : int(ay) + 2, int(ax) - 1 : int(ax) + 2, 3]
            self.assertTrue(((window < 90) & (alpha == 255)).any(), f"eye at x={eye_x} vanished")
        body_luma = float(np.median(luma[arr[..., 3] == 255]))
        self.assertGreater(body_luma, 180, "the body stays light")

    @unittest.skipUnless((_env.SAMPLES / "01_transparent_pet.png").exists(), "samples not generated")
    def test_sample_pet_keeps_its_eyes(self) -> None:
        for grid in (24, 32):
            art = np.asarray(pixelate(Image.open(_env.SAMPLES / "01_transparent_pet.png"), grid, outline=False))
            luma = art[..., :3].astype(float) @ LUMA
            face = slice(int(grid * 0.45), int(grid * 0.75))
            half = art.shape[1] // 2
            for side in (slice(0, half), slice(half, None)):
                dark = (luma[face, side] < 90) & (art[face, side, 3] == 255)
                self.assertTrue(dark.any(), f"an eye vanished at grid {grid}")

    def test_soft_edges_do_not_go_dark(self) -> None:
        img, d = canvas(300, 300)          # transparent pixels are black underneath
        d.ellipse([20, 20, 280, 280], fill=(250, 220, 120, 255))
        img = soft_edges(img, 6.0, (250, 220, 120))
        colors = opaque_colors(pixelate(img, 24, outline=False))
        lightest_dark = min(np.dot(c, LUMA) for c in colors)
        self.assertGreater(lightest_dark, np.dot((250, 220, 120), LUMA) - 15)

    def test_outline_only_beside_light_edges(self) -> None:
        img, d = canvas(200, 200)
        d.rectangle([20, 20, 99, 179], fill=(30, 40, 90, 255))     # dark left half
        d.rectangle([100, 20, 179, 179], fill=(250, 225, 110, 255))  # light right half
        plain = np.asarray(pixelate(img, 32, outline=False))
        outlined = np.asarray(pixelate(img, 32))
        self.assertEqual(outlined.shape[:2], (plain.shape[0] + 2, plain.shape[1] + 2))
        inner = outlined[1:-1, 1:-1]
        solid = plain[..., 3] == 255
        self.assertTrue(np.array_equal(inner[solid], plain[solid]), "the figure itself is unchanged")
        added = (outlined[..., 3] == 255).copy()
        added[1:-1, 1:-1] &= ~solid
        self.assertTrue(added.any(), "light edges get an outline")
        light = np.zeros_like(added)
        light[1:-1, 1:-1] = solid & (plain[..., :3].astype(float) @ LUMA > 140)
        beside_light = np.zeros_like(added)
        beside_light[1:, :] |= light[:-1, :]
        beside_light[:-1, :] |= light[1:, :]
        beside_light[:, 1:] |= light[:, :-1]
        beside_light[:, :-1] |= light[:, 1:]
        self.assertFalse((added & ~beside_light).any(), "outline pixels only sit beside light pixels")
        self.assertEqual(outlined[outlined.shape[0] // 2, 0, 3], 0, "no outline beside the dark side")
        outline_colors = {tuple(px[:3]) for px in outlined[added]}
        self.assertEqual(len(outline_colors), 1)
        self.assertLess(np.dot(next(iter(outline_colors)), LUMA), 90, "the outline is dark")

    def test_odd_inputs(self) -> None:
        dot = pixelate(Image.new("RGBA", (1, 1), BODY), 32, outline=False)
        self.assertEqual(dot.size, (32, 32))
        thin = pixelate(Image.new("RGBA", (6, 500), BODY), 24, outline=False)
        self.assertEqual(thin.size, (1, 24))
        wide = pixelate(Image.new("RGBA", (900, 30), BODY), 24, outline=False)
        self.assertEqual(wide.size, (720, 24))
        empty = pixelate(Image.new("RGBA", (40, 40), (0, 0, 0, 0)), 24)
        self.assertFalse(np.asarray(empty.getchannel("A")).any())
        rgb = pixelate(Image.new("RGB", (40, 80), (90, 160, 220)), 24, outline=False)
        self.assertEqual(rgb.size, (12, 24))
        self.assertTrue((np.asarray(rgb.getchannel("A")) == 255).all())
        with self.assertRaises(ValueError):
            pixelate(self.figure, 0)


if __name__ == "__main__":
    unittest.main()
