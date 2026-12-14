"""The app end to end, offscreen: wizard, editor, My Pets, settings, tray, messages."""
from __future__ import annotations

import _env  # noqa: F401

import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from storage import autostart, paths
from test_storage import FakeWinreg
from ui import editor as editor_mod
from ui import theme, widgets
from ui import wizard as wizard_mod

APP = _env.qapp()
theme.apply_theme(APP)
SAMPLES = _env.SAMPLES


def pump(seconds: float, until=None) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        APP.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.005)
    return bool(until()) if until else True


class AppCase(unittest.TestCase):
    def setUp(self) -> None:
        import shutil

        shutil.rmtree(paths.pets_dir(), ignore_errors=True)
        paths.settings_file().unlink(missing_ok=True)
        self.fake_reg = FakeWinreg()
        for target, value in ((autostart, "_winreg"),):
            p = mock.patch.object(target, value, return_value=self.fake_reg)
            p.start()
            self.addCleanup(p.stop)
        self.informed: list[tuple[str, str]] = []
        for name, fn in (("inform", lambda parent, title, text, ok="OK": self.informed.append((title, text))),
                         ("confirm", lambda *a, **k: True)):
            p = mock.patch.object(widgets, name, side_effect=fn)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(wizard_mod, "MIN_WAIT", 0.0)
        p.start()
        self.addCleanup(p.stop)
        from ui.app import PetMakerApp

        self.app = PetMakerApp(APP)
        self.addCleanup(self._close)

    def _close(self) -> None:
        self.app.manager.shutdown()
        for w in (self.app.wizard, self.app.library_window, self.app.settings_window):
            if w is not None:
                w.close()
        pump(0.05)

    def make_pet_through_wizard(self, sample: str = "02_cartoon_on_color.png", name: str = "Robin",
                                personality: str = "playful", size: str = "small", pixel: bool = False) -> None:
        self.app.open_wizard(SAMPLES / sample)
        wiz = self.app.wizard
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.preview), "reached the preview")
        wiz.preview.size_choice.button(size).click()
        wiz.preview.pixel.setChecked(pixel)
        wiz.preview.ok.click()
        self.assertIs(wiz.stack.currentWidget(), wiz.personality)
        wiz.personality.name.setText(name)
        wiz.personality.picker.cards[personality].click()
        wiz.personality.create_button.click()
        pump(0.2)


class WizardTests(AppCase):
    def test_first_run_opens_the_wizard_and_three_clicks_make_a_pet(self) -> None:
        self.app.start(background=False)
        self.assertIsNotNone(self.app.wizard)
        self.assertIs(self.app.wizard.stack.currentWidget(), self.app.wizard.welcome)
        self.make_pet_through_wizard(pixel=True)
        pets = self.app.library.list()
        self.assertEqual(len(pets), 1)
        rec = pets[0]
        self.assertEqual((rec.name, rec.personality, rec.size, rec.pixel_art), ("Robin", "playful", "small", True))
        self.assertEqual(rec.pixel_detail, "fine")
        self.assertIn(rec.id, self.app.manager.windows, "the new pet is on the desktop")
        self.assertIsNone(self.app.wizard, "the wizard closed itself")
        self.assertTrue(self.app.library.can_touch_up(rec))
        self.assertTrue(self.app.settings.welcomed)

    def test_pixel_detail_choice(self) -> None:
        self.app.open_wizard(SAMPLES / "02_cartoon_on_color.png")
        wiz = self.app.wizard
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.preview))
        page = wiz.preview
        self.assertTrue(page.pixel.isChecked(), "pixel art is the default")
        self.assertFalse(page.detail.isHidden())
        self.assertEqual(page.pixel_detail(), "fine")
        page.pixel.setChecked(False)
        self.assertTrue(page.detail.isHidden(), "no detail choice without the pixel look")
        page.pixel.setChecked(True)
        page.detail.button("chunky").click()
        self.assertEqual(page.preview._detail, "chunky")
        page.ok.click()
        wiz.personality.create_button.click()
        pump(0.2)
        rec = self.app.library.list()[0]
        self.assertEqual((rec.pixel_art, rec.pixel_detail), (True, "chunky"))
        win = self.app.manager.windows[rec.id]
        self.assertEqual(win.sprite.k, 4)  # chunky: every art pixel is 4 x 4

    def test_defaults_need_no_typing(self) -> None:
        self.app.open_wizard(SAMPLES / "01_transparent_pet.png")
        wiz = self.app.wizard
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.preview))
        wiz.preview.ok.click()
        wiz.personality.create_button.click()
        pump(0.2)
        rec = self.app.library.list()[0]
        self.assertEqual((rec.personality, rec.size), ("calm", "medium"))
        self.assertTrue(rec.name)

    def test_unclear_picture_opens_the_touch_up_brush(self) -> None:
        self.app.open_wizard(SAMPLES / "tricky" / "no_subject.jpg")
        wiz = self.app.wizard
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.editor))
        self.assertIn("couldn't find the character clearly", wiz.editor.banner.text.text())
        self.assertEqual(wiz.editor.canvas.mode, "keep")
        wiz.editor.ok.click()
        self.assertIs(wiz.stack.currentWidget(), wiz.preview)

    def test_broken_files_get_a_kind_message(self) -> None:
        self.app.open_wizard()
        wiz = self.app.wizard
        for name in ("corrupt.png", "not_a_picture.png", "empty.png", "truncated.jpg"):
            path = SAMPLES / "tricky" / name
            if not path.exists():
                continue
            wiz.load_path(path)
            self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.welcome and wiz.welcome.banner.isVisibleTo(wiz)))
            text = wiz.welcome.banner.text.text()
            self.assertTrue(text)
            for bad in ("Traceback", "Error", "error", "Exception", "PIL", "errno"):
                self.assertNotIn(bad, text, f"{name}: {text}")

    def test_paste_without_a_picture_explains(self) -> None:
        QApplication.clipboard().setText("just words")
        self.app.open_wizard()
        self.app.wizard.paste()
        self.assertIn("no picture to paste", self.app.wizard.welcome.banner.text.text())

    def test_paste_a_picture(self) -> None:
        img = QImage(str(SAMPLES / "01_transparent_pet.png"))
        QApplication.clipboard().setImage(img)
        self.app.open_wizard()
        wiz = self.app.wizard
        wiz.paste()
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.preview))

    def test_tiny_sprite_suggests_pixel_art(self) -> None:
        self.app.open_wizard(SAMPLES / "06_tiny_sprite.png")
        wiz = self.app.wizard
        self.assertTrue(pump(20, lambda: wiz.stack.currentWidget() is wiz.preview))
        self.assertTrue(wiz.preview.pixel_art())
        self.assertTrue(wiz.preview.banner.isVisibleTo(wiz), "the small-picture note is shown")

    def test_try_another_picture_ignores_the_old_one(self) -> None:
        self.app.open_wizard(SAMPLES / "05_very_large.jpg")
        wiz = self.app.wizard
        wiz.restart()
        pump(4)
        self.assertIs(wiz.stack.currentWidget(), wiz.welcome, "a late result must not pop up")


class EditorTests(unittest.TestCase):
    def test_erase_keep_undo(self) -> None:
        original = Image.new("RGBA", (200, 200), (200, 60, 60, 255))
        cut = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        ImageDraw.Draw(cut).rectangle((50, 50, 150, 150), fill=(200, 60, 60, 255))
        page = editor_mod.EditorPage()
        page.resize(800, 600)
        page.load(original, cut)
        canvas = page.canvas
        canvas.brush = 40
        canvas.mode = "erase"
        canvas.stroke(QPointF(100, 100), QPointF(100, 100))
        self.assertEqual(page.result().getpixel((100, 100))[3], 0)
        canvas.mode = "keep"
        canvas._push()
        canvas.stroke(QPointF(20, 20), QPointF(30, 20))
        self.assertEqual(page.result().getpixel((25, 20)), (200, 60, 60, 255), "Keep brings back the real pixels")
        canvas.undo()
        self.assertEqual(page.result().getpixel((25, 20))[3], 0)
        canvas.start_over()
        self.assertEqual(page.result().getpixel((100, 100))[3], 255)

    def test_done_refuses_an_empty_pet(self) -> None:
        page = editor_mod.EditorPage()
        page.load(Image.new("RGBA", (50, 50), (1, 2, 3, 255)), Image.new("RGBA", (50, 50), (0, 0, 0, 0)))
        got = []
        page.done.connect(got.append)
        page.ok.click()
        self.assertEqual(got, [])
        self.assertIn("nothing left", page.banner.text.text())

    def test_big_pictures_are_edited_at_1024(self) -> None:
        page = editor_mod.EditorPage()
        page.load(Image.new("RGBA", (2048, 1536), (9, 9, 9, 255)), Image.new("RGBA", (2048, 1536), (9, 9, 9, 255)))
        self.assertEqual(page.result().size, (1024, 768))


class LibraryAndSettingsTests(AppCase):
    def test_my_pets_lists_toggles_and_deletes(self) -> None:
        self.make_pet_through_wizard()
        self.app.open_library()
        lib = self.app.library_window
        self.assertEqual(len(lib.cards), 1)
        card = lib.cards[0]
        card.switch.click()
        pump(0.05)
        self.assertFalse(self.app.manager.windows)
        self.assertFalse(self.app.library.list()[0].running)
        lib.cards[0].switch.click()
        self.assertTrue(self.app.manager.windows)
        lib.cards[0]._delete()
        pump(0.05)
        self.assertEqual(self.app.library.list(), [])
        self.assertEqual(lib.cards, [])

    def test_edit_dialog_saves_and_refreshes(self) -> None:
        from ui.library_window import PetEditDialog

        self.make_pet_through_wizard()
        rec = self.app.library.list()[0]
        d = PetEditDialog(self.app, rec)
        d.name.setText("Bert")
        d.picker.cards["sleepy"].click()
        d.size_choice.button("large").click()
        d.turn.setChecked(True)
        self.assertTrue(d.detail.isHidden(), "this pet uses the smooth look")
        d.pixel.setChecked(True)
        d.detail.button("normal").click()
        d.save.click()
        back = self.app.library.get(rec.id)
        self.assertEqual((back.name, back.personality, back.size, back.faces_left), ("Bert", "sleepy", "large", True))
        self.assertEqual((back.pixel_art, back.pixel_detail), (True, "normal"))
        win = self.app.manager.windows[rec.id]
        self.assertEqual(win.controller.p.key, "sleepy")
        self.assertGreater(win.sprite.height, 150)

    def test_settings_apply_at_once(self) -> None:
        self.make_pet_through_wizard()
        self.app.open_settings()
        sw = self.app.settings_window
        sw.quiet.switch.click()
        self.assertTrue(self.app.settings.quiet_mode)
        self.assertTrue(all(w.controller.quiet for w in self.app.manager.windows.values()))
        from storage import settings as store

        self.assertTrue(store.load_settings().quiet_mode, "saved to disk")
        sw.autostart.switch.click()
        self.assertTrue(self.app.settings.start_with_windows)
        self.assertIn("--background", self.fake_reg.values["PetMaker"])
        sw.autostart.switch.click()
        self.assertEqual(self.fake_reg.values, {})
        sw.size_choice.button("tiny").click()
        self.assertTrue(all(r.size == "tiny" for r in self.app.library.list()))

    def test_autostart_failure_is_explained(self) -> None:
        self.app.open_settings()
        sw = self.app.settings_window
        with mock.patch.object(autostart, "set_enabled", return_value=False):
            sw.autostart.switch.click()
        self.assertFalse(sw.autostart.isChecked())
        self.assertFalse(self.app.settings.start_with_windows)
        self.assertTrue(self.informed)

    def test_copy_support_info_and_offline_note(self) -> None:
        self.app.open_settings()
        sw = self.app.settings_window
        sw.copy.click()
        text = QApplication.clipboard().text()
        self.assertIn("PetMaker", text)
        self.assertIn("Pets: 0", text)
        self.assertIn("never leave this computer", sw.offline.text.text())

    def test_pet_file_round_trip_through_the_app(self) -> None:
        from storage import petfile

        self.make_pet_through_wizard()
        rec = self.app.library.list()[0]
        dest = paths.data_dir() / "robin.pet"
        petfile.export_pet(self.app.library, rec.id, dest)
        self.app.handle_message({"action": "open", "path": str(dest)})
        names = sorted(r.name for r in self.app.library.list())
        self.assertEqual(names, ["Robin", "Robin 2"])
        self.assertEqual(len(self.app.manager.windows), 2)


class AppTests(AppCase):
    def test_background_start_restores_pets_quietly(self) -> None:
        self.make_pet_through_wizard()
        self.app.manager.shutdown()
        from ui.app import PetMakerApp

        again = PetMakerApp(APP)
        self.addCleanup(again.manager.shutdown)
        again.start(background=True)
        self.assertEqual(len(again.manager.windows), 1)
        self.assertIsNone(again.wizard)
        self.assertIsNone(again.library_window)

    def test_second_launch_messages(self) -> None:
        self.app.handle_message({"action": "show"})
        self.assertIsNotNone(self.app.wizard, "no pets yet: make one")
        self.app.wizard.close()
        pump(0.05)
        self.make_pet_through_wizard()
        self.app.handle_message({"action": "show"})
        self.assertIsNotNone(self.app.library_window)
        self.app.handle_message({"action": "noop"})
        self.app.handle_message({"action": "open", "path": 5})  # nonsense is ignored

    def test_tray_hide_and_show(self) -> None:
        self.make_pet_through_wizard()
        tray = self.app.tray
        tray.toggle_action.trigger()
        self.assertTrue(self.app.manager.all_hidden)
        self.assertEqual(tray.toggle_action.text(), "Show pets")
        tray.toggle_action.trigger()
        self.assertFalse(self.app.manager.all_hidden)
        self.assertEqual(tray.toggle_action.text(), "Hide pets")

    def test_quit_saves_positions(self) -> None:
        self.make_pet_through_wizard()
        win = next(iter(self.app.manager.windows.values()))
        win.controller.foot = (321.0, win.controller.foot[1])
        with mock.patch.object(APP, "quit"):
            self.app.quit()
        rec = self.app.library.list()[0]
        self.assertEqual(rec.position["x"], 321.0)

    def test_every_icon_paints(self) -> None:
        for name in theme.ICON_NAMES:
            pm = theme.icon_for(name, theme.INK, 24).pixmap(24, 24)
            img = pm.toImage()
            painted = any(img.pixelColor(x, y).alpha() > 0 for x in range(24) for y in range(24))
            self.assertTrue(painted, name)
        self.assertFalse(theme.app_icon().isNull())


if __name__ == "__main__":
    unittest.main()
