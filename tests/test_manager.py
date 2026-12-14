"""PetManager: restoring pets, positions, settings, fullscreen, broken pets (offscreen)."""
from __future__ import annotations

import _env  # noqa: F401

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw
from PySide6.QtGui import QGuiApplication

from engine import manager as manager_mod
from engine.manager import PetManager
from storage.library import PetLibrary
from storage.settings import AppSettings

APP = _env.qapp()


def picture() -> Image.Image:
    img = Image.new("RGBA", (300, 340), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((20, 20, 280, 330), fill=(200, 220, 255, 255))
    return img


class ManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="mgr-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.lib = PetLibrary(self.dir)
        self.mgr = PetManager(self.lib, AppSettings())
        self.addCleanup(self.mgr.shutdown)

    def test_restores_running_pets_and_skips_broken_ones(self) -> None:
        a = self.lib.create("A", picture())
        b = self.lib.create("B", picture(), running=False)
        c = self.lib.create("C", picture())
        (c.folder / "cutout.png").write_bytes(b"not a png")
        self.assertEqual(self.mgr.start_running(), 1)
        self.assertEqual(list(self.mgr.windows), [a.id])
        self.assertFalse(self.mgr.is_running(b.id))

    def test_new_pets_stand_apart(self) -> None:
        recs = [self.lib.create(n, picture()) for n in "ABC"]
        for r in recs:
            self.mgr.spawn(r, drop_in=False)
        xs = sorted(w.controller.foot[0] for w in self.mgr.windows.values())
        self.assertEqual(len(xs), 3)
        self.assertTrue(all(b - a > 60 for a, b in zip(xs, xs[1:])), xs)

    def test_positions_are_saved_and_restored(self) -> None:
        rec = self.lib.create("Pos", picture())
        win = self.mgr.spawn(rec, drop_in=False)
        g = QGuiApplication.primaryScreen().availableGeometry()
        spot = {"x": g.x() + 250.0, "y": float(g.y() + g.height()), "screen": "x"}
        self.mgr._on_settled(rec.id, spot)
        self.mgr.flush_positions()
        self.assertEqual(self.lib.get(rec.id).position, spot)
        win.controller.foot = (g.x() + 333.0, float(g.y() + g.height()))
        self.mgr.save_all()
        self.assertEqual(self.lib.get(rec.id).position["x"], g.x() + 333.0)
        # A new manager puts it back where it was.
        self.mgr.shutdown()
        other = PetManager(self.lib, AppSettings())
        self.addCleanup(other.shutdown)
        other.start_running()
        self.assertEqual(other.windows[rec.id].controller.foot[0], g.x() + 333.0)

    def test_hide_show_delete(self) -> None:
        rec = self.lib.create("H", picture())
        seen = []
        self.mgr.petsChanged.connect(lambda: seen.append(1))
        self.mgr.spawn(rec, drop_in=False)
        self.mgr.hide_pet(rec.id)
        self.assertFalse(self.mgr.is_running(rec.id))
        self.assertFalse(self.lib.get(rec.id).running)
        self.mgr.show_pet(rec.id)
        self.assertTrue(self.mgr.is_running(rec.id))
        self.assertTrue(self.lib.get(rec.id).running)
        self.assertTrue(self.mgr.delete_pet(rec.id))
        self.assertIsNone(self.lib.get(rec.id))
        self.assertFalse(self.mgr.windows)
        self.assertGreaterEqual(len(seen), 4)

    def test_settings_reach_every_pet(self) -> None:
        recs = [self.lib.create(n, picture()) for n in "XY"]
        for r in recs:
            self.mgr.spawn(r, drop_in=False)
        self.mgr.apply_settings(AppSettings(quiet_mode=True, always_on_top=False))
        for win in self.mgr.windows.values():
            self.assertTrue(win.controller.quiet)
            self.assertFalse(win._options.always_on_top)

    def test_refresh_applies_a_new_size_and_personality(self) -> None:
        rec = self.lib.create("R", picture())
        win = self.mgr.spawn(rec, drop_in=False)
        rec.size, rec.personality = "large", "sleepy"
        self.lib.save(rec)
        self.mgr.refresh_pet(rec.id)
        self.assertGreater(win.sprite.height, 150)
        self.assertEqual(win.controller.p.key, "sleepy")

    def test_fullscreen_app_pauses_pets_on_its_monitor_only(self) -> None:
        rec = self.lib.create("F", picture())
        win = self.mgr.spawn(rec, drop_in=False)
        here = "\\\\.\\DISPLAY1"  # Windows device names, not Qt's monitor-model names
        on_display1 = mock.patch.object(manager_mod.winapi, "window_monitor", return_value=here)
        on_display1.start()
        self.addCleanup(on_display1.stop)
        with mock.patch.object(manager_mod.winapi, "fullscreen_monitor", return_value=here):
            self.mgr._check_fullscreen()
            self.assertTrue(win.paused)
        with mock.patch.object(manager_mod.winapi, "fullscreen_monitor", return_value="\\\\.\\DISPLAY9"):
            self.mgr._check_fullscreen()
            self.assertFalse(win.paused)
        with mock.patch.object(manager_mod.winapi, "fullscreen_monitor", return_value=None):
            self.mgr._check_fullscreen()
            self.assertFalse(win.paused, "back when the fullscreen app is gone")
        with mock.patch.object(manager_mod.winapi, "fullscreen_monitor", return_value=here):
            self.mgr.apply_settings(AppSettings(fullscreen_friendly=False))
            self.mgr._check_fullscreen()
            self.assertFalse(win.paused, "the setting is off: pets stay")

    def test_tray_hide_all(self) -> None:
        rec = self.lib.create("T", picture())
        win = self.mgr.spawn(rec, drop_in=False)
        self.mgr.set_all_visible(False)
        self.assertTrue(self.mgr.all_hidden)
        self.mgr._check_fullscreen()
        self.assertTrue(win.paused, "the fullscreen watcher doesn't bring hidden pets back")
        self.mgr.set_all_visible(True)
        self.assertFalse(win.paused)


if __name__ == "__main__":
    unittest.main()
