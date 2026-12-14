"""The pet's body: sprite rendering, the pet window and the effects overlay.

Offscreen Qt only (no real windows on the desktop); a fake clock drives frames.
"""
from __future__ import annotations

import _env  # noqa: F401

import math
import random
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QGuiApplication, QImage, QMouseEvent, QPainter

from engine import personality, winapi
from engine.overlay import EffectsOverlay
from engine.pet_window import FAST_MS, SLOW_MS, EngineOptions, PetLook, PetWindow
from engine.pose import Pose, S, TickResult
from engine.renderer import EDGE_FLOOR, PetSprite
from imaging import loader
from imaging.convert import qimage_to_pil

APP = _env.qapp()


def blob(size=(300, 360), left_eye_only: bool = False) -> Image.Image:
    """A simple character: body ellipse + a single eye on the right (so mirroring shows)."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((30, 40, size[0] - 30, size[1] - 10), fill=(255, 170, 190, 255))
    d.ellipse((size[0] * 0.62, size[1] * 0.38, size[0] * 0.72, size[1] * 0.48), fill=(40, 30, 40, 255))
    return img


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def alpha_of(img: QImage) -> np.ndarray:
    return np.asarray(qimage_to_pil(img))[..., 3]


class SpriteTests(unittest.TestCase):
    def test_height_and_feet(self) -> None:
        for dpr in (1.0, 1.25, 1.5, 2.0):
            s = PetSprite(blob(), 112, dpr=dpr)
            self.assertAlmostEqual(s.height, 112, delta=1.0 / dpr + 1e-6)
            self.assertEqual(s.pixmap.height(), round(112 * dpr))
            self.assertAlmostEqual(s.pixmap.devicePixelRatio(), dpr)
            self.assertAlmostEqual(s.foot[1], s.height, delta=1.5 / dpr)
            self.assertAlmostEqual(s.foot[0], s.width / 2, delta=2.0)

    def test_no_faint_edge_alpha(self) -> None:
        s = PetSprite(blob(), 112, dpr=1.5)
        a = np.asarray(s.image)[..., 3]
        faint = (a > 0) & (a < EDGE_FLOOR)
        self.assertFalse(faint.any(), "faint pixels would catch clicks while invisible")

    def test_faces_left_is_mirrored_once(self) -> None:
        right = PetSprite(blob(), 100)
        left = PetSprite(Image.fromarray(np.asarray(blob())[:, ::-1].copy()), 100, faces_left=True)
        np.testing.assert_array_equal(np.asarray(right.image), np.asarray(left.image))

    def test_pixel_art_is_crisp_integer_scaled(self) -> None:
        s = PetSprite(blob(), 112, pixel_art=True, pixel_grid=24, dpr=1.0)
        arr = np.asarray(s.image)  # the first idle frame, on the shared canvas
        art_h = 24 + 2  # grid + outline
        k = s.k
        self.assertGreaterEqual(k, 3)
        self.assertAlmostEqual(s.height, art_h * k)
        self.assertEqual(arr.shape[0] % k, 0)
        self.assertEqual(arr.shape[1] % k, 0)
        blocks = arr.reshape(arr.shape[0] // k, k, arr.shape[1] // k, k, 4)
        self.assertTrue((blocks == blocks[:, :1, :, :1, :]).all(), "every art pixel is a solid k x k block")
        self.assertTrue(set(np.unique(arr[..., 3])) <= {0, 255}, "hard alpha")

    def test_pixel_art_shows_frames_never_bends(self) -> None:
        s = PetSprite(blob(), 112, pixel_art=True, pixel_grid=24, dpr=1.0)

        def draw(pose: Pose) -> np.ndarray:
            img = QImage(400, 400, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(0)
            p = QPainter(img)
            s.paint(p, QPointF(200, 300), pose)
            p.end()
            return np.asarray(qimage_to_pil(img))

        still = draw(Pose(state="idle", t=0.0))
        bent = draw(Pose(state="idle", t=0.0, rot=25.0, sx=1.3, sy=0.7, dx=9.0))
        np.testing.assert_array_equal(still, bent)  # squash, tilt and offset are ignored
        self.assertTrue(set(np.unique(still[..., 3])) <= {0, 255}, "crisp: no smoothed edges")
        hop = draw(Pose(state="react", t=0.3))  # mid-jump: lifted off the floor
        self.assertFalse(hop[299].any() and not still[299].any())
        self.assertLess(np.nonzero(hop[..., 3])[0].max(), np.nonzero(still[..., 3])[0].max())
        left = draw(Pose(state="walk", t=0.0, flip=True))
        right = draw(Pose(state="walk", t=0.0))
        self.assertFalse(np.array_equal(left, right), "facing left mirrors the frame")

    def test_pixel_bounds_follow_the_frame(self) -> None:
        s = PetSprite(blob(), 112, pixel_art=True, pixel_grid=24, dpr=1.0)
        l, t, r, b = s.bounds(Pose(state="idle"))
        self.assertAlmostEqual(b, 0.0)
        self.assertLess(t, -s.height * 0.9)
        _, t2, _, b2 = s.bounds(Pose(state="react", t=0.3))
        self.assertLess(b2, 0.0)  # off the floor
        self.assertLess(t2, t)
        fl, _, fr, _ = s.bounds(Pose(state="idle", flip=True))
        self.assertAlmostEqual(fl, -r)
        self.assertAlmostEqual(fr, -l)

    def test_bounds_follow_the_pose(self) -> None:
        s = PetSprite(blob(), 100)
        fx, fy = s.foot
        l, t, r, b = s.bounds(Pose())
        self.assertAlmostEqual(l, -fx)
        self.assertAlmostEqual(t, -fy)
        self.assertAlmostEqual(r, s.width - fx)
        self.assertAlmostEqual(b, s.height - fy)
        l2, t2, r2, b2 = s.bounds(Pose(flip=True))
        self.assertAlmostEqual(l2, -(s.width - fx))
        self.assertAlmostEqual(r2, fx)
        _, t3, _, _ = s.bounds(Pose(dy=-30.0, sy=1.1))
        self.assertAlmostEqual(t3, -fy * 1.1 - 30.0)
        # 90 degrees clockwise about the feet: (x, y) -> (-y, x), so the head tips to the right.
        l4, _, r4, _ = s.bounds(Pose(rot=90.0))
        self.assertAlmostEqual(l4, -(s.height - fy), places=4)
        self.assertAlmostEqual(r4, fy, places=4)

    def test_paint_matches_bounds_and_dims(self) -> None:
        s = PetSprite(blob(), 100)
        for pose in (Pose(), Pose(flip=True), Pose(rot=25.0, pivot=(0.0, -60.0)), Pose(sx=1.1, sy=0.85, dy=-20.0)):
            img = QImage(400, 400, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(0)
            p = QPainter(img)
            s.paint(p, QPointF(200.0, 300.0), pose)
            p.end()
            a = alpha_of(img)
            ys, xs = np.nonzero(a)
            l, t, r, b = s.bounds(pose)
            self.assertGreaterEqual(xs.min(), 200 + l - 2, pose)
            self.assertLessEqual(xs.max(), 200 + r + 2, pose)
            self.assertGreaterEqual(ys.min(), 300 + t - 2, pose)
            self.assertLessEqual(ys.max(), 300 + b + 2, pose)

        def brightness(dim: float) -> float:
            img = QImage(300, 300, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(0)
            p = QPainter(img)
            s.paint(p, QPointF(150.0, 250.0), Pose(dim=dim))
            p.end()
            arr = np.asarray(qimage_to_pil(img)).astype(float)
            m = arr[..., 3] > 250
            return float(arr[..., :3][m].mean())

        self.assertLess(brightness(0.35), brightness(0.0) * 0.8, "a sleeping pet looks darker")
        img = QImage(100, 100, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QPainter(img)
        s.paint(p, QPointF(50.0, 90.0), Pose(alpha=0.0))
        p.end()
        self.assertEqual(int(alpha_of(img).max()), 0)


class PetWindowTests(unittest.TestCase):
    def make(self, *, quiet: bool = True, options: EngineOptions | None = None, position=None, look=None) -> tuple[PetWindow, FakeClock]:
        clock = FakeClock()
        opts = options or EngineOptions(quiet_mode=quiet)
        win = PetWindow(
            "pet1",
            blob(),
            look or PetLook("Mochi", 112),
            personality.get("playful"),
            opts,
            position=position,
            clock=clock,
            rng=random.Random(3),
        )
        self.addCleanup(win.dispose)
        return win, clock

    def run_frames(self, win: PetWindow, clock: FakeClock, seconds: float, fps: float = 30.0, check=None) -> None:
        for _ in range(int(seconds * fps)):
            clock.t += 1.0 / fps
            win.tick_once()
            if check:
                check()

    def floor(self) -> float:
        g = QGuiApplication.primaryScreen().availableGeometry()
        return float(g.y() + g.height())

    def test_window_flags(self) -> None:
        win, _ = self.make()
        flags = win.windowFlags()
        for f in (Qt.WindowType.FramelessWindowHint, Qt.WindowType.Tool, Qt.WindowType.WindowStaysOnTopHint,
                  Qt.WindowType.WindowDoesNotAcceptFocus):
            self.assertTrue(flags & f, f)
        self.assertTrue(win.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        self.assertTrue(win.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating))
        self.assertTrue(win.overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput)
        win.set_options(EngineOptions(always_on_top=False, quiet_mode=True))
        self.assertFalse(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)

    def test_drop_in_lands_and_reports_its_place(self) -> None:
        win, clock = self.make()
        got = []
        win.settled.connect(lambda pid, pos: got.append((pid, pos)))
        win.start(drop_in=True)
        self.assertTrue(win.isVisible())
        self.run_frames(win, clock, 2.5)
        self.assertEqual(len(got), 1)
        pid, pos = got[0]
        self.assertEqual(pid, "pet1")
        self.assertAlmostEqual(pos["y"], self.floor())
        self.assertEqual(pos["screen"], QGuiApplication.primaryScreen().name())
        g = QGuiApplication.primaryScreen().availableGeometry()
        self.assertTrue(g.left() < pos["x"] < g.left() + g.width())

    def test_only_the_character_is_drawn(self) -> None:
        """Click-through relies on alpha 0 everywhere but the character."""
        win, clock = self.make()
        win.start(drop_in=False)
        self.run_frames(win, clock, 1.0)
        shot = win.grab().toImage()
        a = alpha_of(shot)
        dpr = shot.devicePixelRatio()
        self.assertEqual(int(a[0, 0]), 0)
        self.assertEqual(int(a[-1, -1]), 0)
        self.assertGreater(int((a > 200).sum()), 1000, "the character is drawn")
        l, t, r, b = win.sprite.bounds(win._pose)
        fx, fy = -win._box[0] + win._frac[0], -win._box[1] + win._frac[1]
        ys, xs = np.nonzero(a)
        self.assertGreaterEqual(xs.min() / dpr, fx + l - 2)
        self.assertLessEqual(xs.max() / dpr, fx + r + 2)
        self.assertGreaterEqual(ys.min() / dpr, fy + t - 2)
        self.assertLessEqual(ys.max() / dpr, fy + b + 2)
        faint = (a > 0) & (a < 4)
        self.assertLess(int(faint.sum()), 0.02 * int((a > 0).sum()), "no haze around the character")

    def test_window_always_contains_the_drawing(self) -> None:
        win, clock = self.make(quiet=False)
        win.start(drop_in=True)

        def check() -> None:
            l, t, r, b = win.sprite.bounds(win._pose)
            box = win._box
            self.assertLessEqual(box[0], l, win.controller.state)
            self.assertLessEqual(box[1], t, win.controller.state)
            self.assertGreaterEqual(box[2], r, win.controller.state)
            self.assertGreaterEqual(box[3], b, win.controller.state)
            geo = win.geometry()
            fx, fy = win.controller.foot
            self.assertLessEqual(abs(geo.x() - (round(fx) + box[0])), 0)
            self.assertLessEqual(abs(geo.y() - (round(fy) + box[1])), 0)

        self.run_frames(win, clock, 2.0, check=check)
        win.controller.click(clock.t)
        self.run_frames(win, clock, 1.5, check=check)
        win.controller.double_click(clock.t)
        self.run_frames(win, clock, 2.5, check=check)
        # Dragged around wildly: the window grows to fit the swing...
        fx, fy = win.controller.foot
        win.controller.drag_begin((0.0, -100.0), clock.t)
        for i in range(60):
            clock.t += 1 / 30
            win.controller.drag_to((fx + 300 * math.sin(i / 3.0), fy - 200), clock.t)
            win.tick_once()
            check()
        big = win._box
        win.controller.drag_end(clock.t)
        self.run_frames(win, clock, 5.0, check=check)
        # ... and shrinks back once the pet is calm again.
        self.assertLess((win._box[2] - win._box[0]) * (win._box[3] - win._box[1]),
                        (big[2] - big[0]) * (big[3] - big[1]))

    def test_frame_rate_adapts(self) -> None:
        win, clock = self.make()
        win.start(drop_in=True)
        self.assertEqual(win._timer.interval(), FAST_MS)
        seen = []
        self.run_frames(win, clock, 6.0, check=lambda: seen.append(win._timer.interval()))
        self.assertIn(SLOW_MS, seen, "a resting pet ticks slowly")
        self.assertEqual(seen[0], FAST_MS, "falling is smooth")
        win.controller.click(clock.t)
        win.tick_once()
        self.assertEqual(win._timer.interval(), FAST_MS)

    def test_pause_hides_and_resumes(self) -> None:
        win, clock = self.make()
        win.start(drop_in=False)
        win.set_paused(True)
        self.assertFalse(win.isVisible())
        self.assertFalse(win._timer.isActive())
        win.set_paused(False)
        self.assertTrue(win.isVisible())
        self.assertTrue(win._timer.isActive())
        win.stop()
        self.assertFalse(win.isVisible())
        win.set_paused(False)
        self.assertFalse(win.isVisible(), "a stopped pet stays hidden when unpaused")

    def test_restores_its_position(self) -> None:
        g = QGuiApplication.primaryScreen().availableGeometry()
        pos = {"x": g.x() + 300.0, "y": self.floor(), "screen": "whatever"}
        win, clock = self.make(position=pos)
        win.start(drop_in=False)
        self.run_frames(win, clock, 0.5)
        self.assertEqual(win.controller.foot, (pos["x"], pos["y"]))
        self.assertEqual(win.feet_position()["x"], pos["x"])

    def test_bad_positions_fall_back_safely(self) -> None:
        for bad in ({"x": "nope"}, {"x": float("nan"), "y": 3}, {"y": 5}, "junk", {"x": 99999.0, "y": -99999.0}):
            win, clock = self.make(position=bad)  # type: ignore[arg-type]
            win.start(drop_in=False)
            self.run_frames(win, clock, 3.0)
            g = QGuiApplication.primaryScreen().availableGeometry()
            x, y = win.controller.foot
            self.assertTrue(g.left() <= x <= g.left() + g.width(), bad)
            self.assertAlmostEqual(y, self.floor(), msg=str(bad))

    def test_set_look_keeps_the_feet(self) -> None:
        win, clock = self.make()
        win.start(drop_in=False)
        self.run_frames(win, clock, 0.5)
        before = win.controller.foot
        win.set_look(PetLook("Mochi", 160, pixel_art=True, pixel_grid=32))
        self.assertEqual(win.controller.foot, before)
        self.assertAlmostEqual(win.controller.h, win.sprite.height)
        self.assertGreater(win.sprite.height, 140)
        self.run_frames(win, clock, 0.5)

    def _mouse(self, win: PetWindow, kind: QEvent.Type, global_pos: QPointF, button=Qt.MouseButton.LeftButton, buttons=None) -> None:
        local = QPointF(win.mapFromGlobal(global_pos.toPoint()))
        if buttons is None:
            buttons = button if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton
        ev = QMouseEvent(kind, local, global_pos, button, buttons, Qt.KeyboardModifier.NoModifier)
        APP.sendEvent(win, ev)

    def test_click_drag_and_double_click_through_the_mouse(self) -> None:
        win, clock = self.make(quiet=False)
        win.start(drop_in=False)
        self.run_frames(win, clock, 0.5)
        fx, fy = win.controller.foot
        body = QPointF(fx, fy - 50.0)
        # Click: a happy jump.
        self._mouse(win, QEvent.Type.MouseButtonPress, body)
        self._mouse(win, QEvent.Type.MouseButtonRelease, body)
        self.assertEqual(win.controller.state, S.REACT)
        self.assertTrue(win.overlay.active, "hearts show in the overlay")
        self.run_frames(win, clock, 2.0)
        # Double-click: a spin, and the release that follows is not another click.
        self._mouse(win, QEvent.Type.MouseButtonPress, body)
        self._mouse(win, QEvent.Type.MouseButtonRelease, body)
        self._mouse(win, QEvent.Type.MouseButtonDblClick, body)
        self._mouse(win, QEvent.Type.MouseButtonRelease, body)
        self.assertEqual(win.controller.state, S.SPECIAL)
        self.run_frames(win, clock, 3.0)
        # Drag up and away, then let go: it falls back to the floor somewhere else.
        got = []
        win.settled.connect(lambda pid, pos: got.append(pos))
        fx, fy = win.controller.foot
        start = QPointF(fx, fy - 50.0)
        self._mouse(win, QEvent.Type.MouseButtonPress, start)
        for i in range(1, 21):
            clock.t += 1 / 30
            self._mouse(win, QEvent.Type.MouseMove, QPointF(fx - 8 * i, fy - 50 - 10 * i), buttons=Qt.MouseButton.LeftButton)
            win.tick_once()
        self.assertEqual(win.controller.state, S.DRAG)
        self.assertAlmostEqual(win.controller.foot[1], fy - 200.0, delta=1.0)
        self._mouse(win, QEvent.Type.MouseButtonRelease, QPointF(fx - 160, fy - 250))
        self.assertEqual(win.controller.state, S.FALL)
        self.run_frames(win, clock, 3.0)
        self.assertAlmostEqual(win.controller.foot[1], self.floor())
        self.assertLess(win.controller.foot[0], fx - 100)
        self.assertTrue(got)

    def test_hover_wakes_and_menu_is_requested(self) -> None:
        win, clock = self.make()
        win.start(drop_in=False)
        win.sleep_now()
        self.run_frames(win, clock, 2.0)
        self.assertTrue(win.controller.sleeping)
        APP.sendEvent(win, QEvent(QEvent.Type.Enter))
        self.run_frames(win, clock, 1.5)
        self.assertFalse(win.controller.sleeping)
        got = []
        win.menuRequested.connect(lambda pid, pt: got.append((pid, pt)))
        APP.sendEvent(win, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(321, 222)))
        self.assertEqual(got, [("pet1", QPoint(321, 222))])

    def test_speech_bubble_and_sounds_follow_the_settings(self) -> None:
        opts = EngineOptions(quiet_mode=False, sounds=True, speech_bubbles=True, bubble_lines=["Hello there!", "  "])
        win, clock = self.make(options=opts)
        win.start(drop_in=False)
        with mock.patch.object(winapi, "play_sound") as play:
            win._react(TickResult(Pose(), win.controller.foot, False, [], "pop", "", False))
            self.assertEqual(win.overlay._bubble, "Hello there!")
            self.assertTrue(str(play.call_args[0][0]).endswith("pop.wav"))
            win.set_options(EngineOptions(quiet_mode=False, sounds=False, speech_bubbles=False))
            win.overlay.clear()
            win._react(TickResult(Pose(), win.controller.foot, False, [], "pop", "", False))
            self.assertIsNone(win.overlay._bubble)
            self.assertEqual(play.call_count, 1)

    def test_real_picture_end_to_end(self) -> None:
        pic = loader.load_path(_env.SAMPLES / "01_transparent_pet.png").image
        for look in (PetLook("Peach", 80), PetLook("Peach", 160, pixel_art=True, pixel_grid=32, faces_left=True)):
            win = PetWindow("p", pic, look, personality.get("sleepy"), EngineOptions(), clock=FakeClock(), rng=random.Random(1))
            win.start()
            for _ in range(60):
                win._clock.t += 1 / 30  # type: ignore[attr-defined]
                win.tick_once()
            a = alpha_of(win.grab().toImage())
            self.assertGreater(int((a == 255).sum()), 500)
            self.assertEqual(int(a[0, 0]), 0)
            win.dispose()


class OverlayTests(unittest.TestCase):
    def test_effects_show_then_hide(self) -> None:
        ov = EffectsOverlay(rng=random.Random(1))
        self.addCleanup(ov.close)
        self.assertFalse(ov.step(1 / 30))
        ov.emit_effect("heart", (400.0, 300.0), 3, 18.0)
        ov.emit_effect("sparkle", (400.0, 300.0), 4, 18.0)
        self.assertTrue(ov.step(1 / 30))
        self.assertTrue(ov.isVisible())
        self.assertTrue(ov.geometry().contains(QPoint(400, 300)))
        shot = alpha_of(ov.grab().toImage())
        self.assertGreater(int((shot > 0).sum()), 50, "something is drawn")
        for _ in range(120):
            ov.step(1 / 30)
        self.assertFalse(ov.isVisible())
        self.assertFalse(ov.active)

    def test_every_particle_kind_draws(self) -> None:
        for kind in ("heart", "sparkle", "z", "question", "dust", "note"):
            ov = EffectsOverlay(rng=random.Random(2))
            ov.emit_effect(kind, (200.0, 200.0), 2, 20.0)
            for _ in range(8):
                ov.step(1 / 30)
            self.assertGreater(int((alpha_of(ov.grab().toImage()) > 0).sum()), 10, kind)
            ov.close()

    def test_speech_bubble(self) -> None:
        ov = EffectsOverlay()
        self.addCleanup(ov.close)
        ov.say("Hi! I'm right here.", (500.0, 400.0))
        self.assertTrue(ov.step(1 / 30))
        geo = ov.geometry()
        self.assertLess(geo.top(), 400)
        self.assertGreater(geo.bottom(), 380)
        ov.say("   ", (0.0, 0.0))  # blank lines are ignored
        self.assertEqual(ov._bubble, "Hi! I'm right here.")
        for _ in range(int(8 * 30)):
            ov.step(1 / 30)
        self.assertFalse(ov.active)


class WinApiTests(unittest.TestCase):
    def test_helpers_never_raise(self) -> None:
        result = winapi.fullscreen_monitor()
        self.assertTrue(result is None or isinstance(result, str))
        self.assertGreaterEqual(winapi.system_idle_seconds(), 0.0)
        winapi.play_sound(_env.SAMPLES / "does-not-exist.wav")


if __name__ == "__main__":
    unittest.main()
