"""The pixel-art frames (engine.frames): Quiet-Knight-style sprite animation."""
from __future__ import annotations

import _env  # noqa: F401

import unittest

import numpy as np
from PIL import Image, ImageDraw

from engine import frames
from engine.pose import S


def face(eyes: bool = True) -> Image.Image:
    """A 20 x 30 pixel-art critter: dark outline, light face, two dark eyes."""
    img = Image.new("RGBA", (20, 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2, 0, 17, 14), fill=(240, 240, 235, 255), outline=(20, 20, 28, 255))  # head
    d.rectangle((5, 13, 14, 28), fill=(60, 70, 160, 255), outline=(20, 20, 28, 255))  # body
    d.rectangle((6, 29, 8, 29), fill=(20, 20, 28, 255))
    d.rectangle((11, 29, 13, 29), fill=(20, 20, 28, 255))
    if eyes:
        d.rectangle((6, 5, 7, 7), fill=(15, 15, 20, 255))
        d.rectangle((12, 5, 13, 7), fill=(15, 15, 20, 255))
    return img


class FrameTests(unittest.TestCase):
    def test_every_state_has_an_animation(self) -> None:
        fs = frames.build_frames(face())
        for state in S:
            name = frames.STATE_ANIM[state.value]
            self.assertIn(name, fs.anims, state)
        self.assertIn("blink", fs.anims)

    def test_frames_share_a_canvas_and_stay_crisp(self) -> None:
        fs = frames.build_frames(face())
        w, h = fs.size
        art = np.array(face())
        art_colours = {tuple(c) for c in art[art[..., 3] > 0][:, :3]}
        for name, anim in fs.anims.items():
            self.assertEqual(len(anim.frames), len(anim.ms), name)
            for f in anim.frames:
                self.assertEqual(f.shape, (h, w, 4), name)
                self.assertTrue(set(np.unique(f[..., 3])) <= {0, 255}, name)
                colours = {tuple(c) for c in f[f[..., 3] > 0][:, :3]}
                self.assertTrue(colours <= art_colours, f"{name}: only the picture's own colours")

    def test_standing_frames_touch_the_floor_at_the_centre(self) -> None:
        fs = frames.build_frames(face())
        w, h = fs.size
        for name in ("idle", "walk", "sit", "land"):
            f = fs.anims[name].frames[0]
            ys, xs = np.nonzero(f[..., 3])
            self.assertEqual(ys.max(), h - 1, name)
            self.assertLessEqual(abs((xs.min() + xs.max() + 1) / 2 - w / 2), 2, name)

    def test_hop_leaves_the_floor_and_head_is_never_distorted(self) -> None:
        fs = frames.build_frames(face())
        top = fs.anims["react"].frames[2]
        self.assertLess(np.nonzero(top[..., 3])[0].max(), fs.size[1] - 1)
        def head(f):  # the top 5 rows of the figure, cropped to what is drawn there
            ys = np.nonzero(f[..., 3])[0]
            band = f[ys.min():ys.min() + 5]
            xs = np.nonzero(band[..., 3].any(axis=0))[0]
            return band[:, xs.min():xs.max() + 1]

        stand, sit = fs.anims["idle"].frames[0], fs.anims["sit"].frames[1]  # sit: body squashed
        np.testing.assert_array_equal(head(stand), head(sit))
        self.assertLess(np.nonzero(stand[..., 3])[0].min(), np.nonzero(sit[..., 3])[0].min())  # just lower

    def test_eyes_blink_and_close_for_sleep(self) -> None:
        fs = frames.build_frames(face())
        self.assertTrue(fs.has_eyes)
        open_eyes = fs.anims["idle"].frames[0]
        closed = fs.anims["blink"].frames[1]
        self.assertFalse(np.array_equal(open_eyes, closed))
        dark = lambda f: int(((f[..., :3].sum(axis=2) < 120) & (f[..., 3] > 0)).sum())
        self.assertLess(dark(closed), dark(open_eyes))
        plain = frames.build_frames(face(eyes=False))
        self.assertFalse(plain.has_eyes)
        self.assertEqual(plain.pick("idle", frames.BLINK_EVERY - 0.05)[0], "idle")

    def test_pick_follows_time(self) -> None:
        fs = frames.build_frames(face())
        self.assertEqual(fs.pick("idle", 0.0), ("idle", 0))
        self.assertEqual(fs.pick("idle", 1.3), ("idle", 1))
        self.assertEqual(fs.pick("idle", frames.BLINK_EVERY - 0.1)[0], "blink")
        self.assertEqual(fs.pick("walk", 0.17), ("walk", 1))
        self.assertEqual(fs.pick("walk", 0.65), ("walk", 0))  # loops
        last = len(fs.anims["react"].frames) - 1
        self.assertEqual(fs.pick("react", 9.0), ("react", last))  # holds the end
        sit = fs.anims["sit"]
        intro = sum(sit.ms[:2]) / 1000
        cycle = sum(sit.ms[2:]) / 1000
        self.assertEqual(fs.pick("sit", intro + cycle + 0.01)[1], 2)  # the loop skips the sitting-down intro
        self.assertEqual(fs.pick("no such state", 0.0)[0], "idle")

    def test_finer_art_moves_more_pixels(self) -> None:
        small = frames.build_frames(face())
        big = frames.build_frames(face().resize((54, 81), Image.Resampling.NEAREST))

        def lift(fs, name, i):
            f = fs.anims[name].frames[i]
            return fs.size[1] - 1 - int(np.nonzero(f[..., 3])[0].max())

        self.assertEqual(lift(small, "walk", 1), 1)
        self.assertGreater(lift(big, "walk", 1), 1)  # the waddle's bob grows with the sprite
        self.assertGreater(lift(big, "react", 2), lift(small, "react", 2))
        self.assertEqual(len(big.anims["idle"].frames), 4)  # a deeper breath for big art

    def test_tiny_and_odd_pictures(self) -> None:
        for size in ((3, 4), (1, 9), (40, 6)):
            img = Image.new("RGBA", size, (200, 120, 90, 255))
            fs = frames.build_frames(img)
            self.assertIn("idle", fs.anims)
            self.assertEqual(fs.figure, size)


if __name__ == "__main__":
    unittest.main()
