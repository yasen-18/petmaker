"""Settings and the pet library: round trips, and broken or hostile files."""
from __future__ import annotations

import _env  # noqa: F401

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from appinfo import FriendlyError
from storage import paths, settings
from storage.library import PIXEL_DETAIL, SIZES, THUMB, PetLibrary, PetRecord, clean_name, pixel_rows


def picture(size=(400, 500)) -> Image.Image:
    img = Image.new("RGBA", (size[0] + 200, size[1] + 200), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((100, 100, 100 + size[0], 100 + size[1]), fill=(250, 180, 200, 255))
    return img


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        paths.settings_file().unlink(missing_ok=True)

    def test_defaults_and_round_trip(self) -> None:
        s = settings.load_settings()
        self.assertEqual(s, settings.AppSettings())
        self.assertTrue(s.always_on_top and s.fullscreen_friendly)
        self.assertFalse(s.start_with_windows or s.sounds or s.speech_bubbles)
        s.quiet_mode = True
        s.bubble_lines = ["Hello!", "  spaced   out  ", ""]
        self.assertTrue(settings.save_settings(s))
        back = settings.load_settings()
        self.assertTrue(back.quiet_mode)
        self.assertEqual(back.bubble_lines, ["Hello!", "spaced out"])

    def test_corrupt_file_is_set_aside(self) -> None:
        path = paths.settings_file()
        path.write_text("{ not json", encoding="utf-8")
        s = settings.load_settings()
        self.assertEqual(s, settings.AppSettings())
        self.assertTrue(path.with_name(path.stem + ".bad.json").exists())
        self.assertFalse(path.exists())

    def test_invalid_fields_fall_back_one_by_one(self) -> None:
        data = {"quiet_mode": True, "sounds": "yes", "always_on_top": 0, "bubble_lines": "nope", "extra": 1}
        paths.settings_file().write_text(json.dumps(data), encoding="utf-8")
        s = settings.load_settings()
        self.assertTrue(s.quiet_mode)
        self.assertFalse(s.sounds)
        self.assertTrue(s.always_on_top)
        self.assertEqual(s.bubble_lines, settings.DEFAULT_LINES)
        paths.settings_file().write_text("[1, 2]", encoding="utf-8")
        self.assertEqual(settings.load_settings(), settings.AppSettings())

    def test_lines_are_capped(self) -> None:
        s = settings.from_dict({"bubble_lines": ["x" * 500] * 100})
        self.assertEqual(len(s.bubble_lines), settings.MAX_LINES)
        self.assertEqual(len(s.bubble_lines[0]), settings.MAX_LINE_LENGTH)


class LibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="pets-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.lib = PetLibrary(self.dir)

    def test_create_list_and_files(self) -> None:
        big = picture((1500, 1800))
        rec = self.lib.create("Mochi", big, big, personality="playful", size="large", pixel_art=True,
                              pixel_detail="chunky")
        self.assertEqual(rec.name, "Mochi")
        self.assertEqual((rec.personality, rec.size, rec.pixel_art, rec.pixel_detail), ("playful", "large", True, "chunky"))
        self.assertEqual(rec.pixel_grid, 160 // 4 - 2)
        self.assertEqual(rec.height_px, SIZES["large"])
        for name in ("pet.json", "cutout.png", "source.png", "edit.png", "thumb.png"):
            self.assertTrue((rec.folder / name).is_file(), name)
        source, edit = self.lib.load_edit_pair(rec)
        self.assertEqual(source.size, edit.size)
        self.assertLessEqual(max(source.size), 1024)
        self.assertTrue(self.lib.can_touch_up(rec))
        cut = self.lib.load_cutout(rec)
        self.assertLessEqual(max(cut.size), 1024)
        self.assertLess(cut.size[0], 1500 + 200, "trimmed to the character")
        with Image.open(rec.folder / "thumb.png") as t:
            self.assertEqual(t.size, (THUMB, THUMB))
        data = json.loads((rec.folder / "pet.json").read_text(encoding="utf-8"))
        self.assertEqual(data["format"], 1)
        self.assertNotIn("folder", data)
        self.assertEqual([r.id for r in self.lib.list()], [rec.id])
        self.assertEqual(self.lib.get(rec.id), rec)

    def test_names_are_unique_and_tidy(self) -> None:
        a = self.lib.create("Mochi", picture())
        b = self.lib.create("mochi", picture())
        c = self.lib.create("   ", picture())
        self.assertEqual((a.name, b.name, c.name), ("Mochi", "mochi 2", "My pet"))
        self.assertEqual(clean_name("x" * 50), "x" * 24)
        self.assertEqual(self.lib.unique_name("Mochi", ignore_id=a.id), "Mochi")

    def test_save_and_position(self) -> None:
        rec = self.lib.create("Bun", picture())
        rec.position = {"x": 1500.5, "y": 1040.0, "screen": "\\\\.\\DISPLAY1"}
        rec.running = False
        self.assertTrue(self.lib.save(rec))
        back = self.lib.get(rec.id)
        self.assertEqual(back.position, rec.position)
        self.assertFalse(back.running)

    def test_broken_pets_are_skipped(self) -> None:
        good = self.lib.create("Good", picture())
        bad = self.lib.create("Bad", picture())
        (bad.folder / "pet.json").write_text("{{{", encoding="utf-8")
        missing = self.lib.create("Missing", picture())
        (missing.folder / "cutout.png").unlink()
        (self.dir / "not-an-id!").mkdir()
        (self.dir / "stray.txt").write_text("hi", encoding="utf-8")
        self.assertEqual([r.name for r in self.lib.list()], ["Good"])
        self.assertIsNone(self.lib.get("../../etc"))
        self.assertEqual(self.lib.get(good.id).name, "Good")

    def test_invalid_fields_fall_back(self) -> None:
        rec = self.lib.create("Odd", picture())
        data = json.loads((rec.folder / "pet.json").read_text(encoding="utf-8"))
        data.update(personality="grumpy", size="huge", pixel_detail="mega", pixel_art="yes",
                    position={"x": "far", "y": 1}, sheets={"run": {"file": "../../evil.png", "frames": 4, "fps": 8},
                                                           "walk": {"file": "sheets/walk.png", "frames": 6, "fps": 10}})
        (rec.folder / "pet.json").write_text(json.dumps(data), encoding="utf-8")
        back = self.lib.get(rec.id)
        self.assertEqual((back.personality, back.size, back.pixel_detail, back.pixel_art), ("calm", "medium", "fine", False))
        self.assertIsNone(back.position)
        self.assertEqual(list(back.sheets), ["walk"])
        self.assertEqual(back.pixel_grid, pixel_rows("medium", "fine"))

    def test_pixel_rows_give_bigger_pets_more_pixels(self) -> None:
        self.assertEqual(pixel_rows("medium", "fine"), 54)  # + 2 outline rows, x2 = 112 px
        for detail, block in PIXEL_DETAIL.items():
            rows = [pixel_rows(size, detail) for size in SIZES]
            self.assertEqual(rows, sorted(rows), detail)
            for size, height in SIZES.items():
                self.assertLessEqual(abs((pixel_rows(size, detail) + 2) * block - height), block, (size, detail))
        self.assertGreater(pixel_rows("large", "fine"), pixel_rows("large", "chunky"))
        self.assertEqual(pixel_rows("nonsense", "nonsense"), pixel_rows("medium", "fine"))

    def test_pets_from_1_0_get_fine_detail(self) -> None:
        rec = self.lib.create("Old", picture())
        data = json.loads((rec.folder / "pet.json").read_text(encoding="utf-8"))
        data.pop("pixel_detail")
        data["pixel_grid"] = 32  # how 1.0.0 stored it
        (rec.folder / "pet.json").write_text(json.dumps(data), encoding="utf-8")
        back = self.lib.get(rec.id)
        self.assertEqual(back.pixel_detail, "fine")
        self.lib.save(back)
        self.assertNotIn("pixel_grid", json.loads((rec.folder / "pet.json").read_text(encoding="utf-8")))

    def test_update_and_delete(self) -> None:
        rec = self.lib.create("Pip", picture())
        self.assertFalse(self.lib.can_touch_up(rec), "no picture was kept")
        self.assertTrue(self.lib.update_cutout(rec, picture((100, 120))))
        self.assertLess(self.lib.load_cutout(rec).height, 200)
        both = self.lib.create("Both", picture(), picture())
        source, edit = self.lib.load_edit_pair(both)
        smaller = Image.new("RGBA", edit.size, (0, 0, 0, 0))
        smaller.paste(edit.crop((0, 0, edit.width // 2, edit.height)), (0, 0))
        self.assertTrue(self.lib.update_cutout(both, smaller))
        self.assertLessEqual(self.lib.load_edit_pair(both)[1].getbbox()[2], edit.width // 2, "edit.png follows the touch-up")
        self.assertTrue(self.lib.delete(rec.id))
        self.assertFalse(rec.folder.exists())
        self.assertEqual([r.name for r in self.lib.list()], ["Both"])
        self.assertTrue(self.lib.delete(rec.id), "deleting twice is fine")
        self.assertFalse(self.lib.delete("..\\x"))

    def test_create_failure_is_friendly_and_leaves_nothing(self) -> None:
        with self.assertRaises(FriendlyError) as ctx:
            self.lib.create("Ghost", "not a picture")  # type: ignore[arg-type]
        self.assertNotIn("Traceback", ctx.exception.message)
        self.assertEqual([p for p in self.dir.iterdir()], [])

    def test_record_json_round_trip(self) -> None:
        rec = PetRecord(id="abcdef123456", name="A", sheets={})
        self.assertEqual(rec.to_json()["name"], "A")


class FakeWinreg:
    """Just enough of winreg for autostart, kept in memory (the real registry is never touched)."""

    HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ = object(), 1, 2, 1

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.paths: list[str] = []

    class _Key:
        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

    def OpenKey(self, root, path, reserved, access):  # noqa: N802
        self.paths.append(path)
        return self._Key()

    CreateKeyEx = OpenKey

    def QueryValueEx(self, key, name):  # noqa: N802
        if name not in self.values:
            raise FileNotFoundError(name)
        return self.values[name], self.REG_SZ

    def SetValueEx(self, key, name, reserved, kind, value):  # noqa: N802
        self.values[name] = value

    def DeleteValue(self, key, name):  # noqa: N802
        if name not in self.values:
            raise FileNotFoundError(name)
        del self.values[name]


class AutostartTests(unittest.TestCase):
    def test_one_value_in_the_users_run_key(self) -> None:
        from unittest import mock

        from storage import autostart

        fake = FakeWinreg()
        with mock.patch.object(autostart, "_winreg", return_value=fake):
            self.assertFalse(autostart.is_enabled())
            self.assertTrue(autostart.set_enabled(True))
            self.assertEqual(list(fake.values), ["PetMaker"])
            self.assertIn("--background", fake.values["PetMaker"])
            self.assertTrue(autostart.is_enabled())
            self.assertTrue(autostart.set_enabled(False))
            self.assertEqual(fake.values, {})
            self.assertTrue(autostart.set_enabled(False), "turning it off twice is fine")
        self.assertEqual(set(fake.paths), {autostart.RUN_KEY})


class PetFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="petfile-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.lib = PetLibrary(self.dir / "pets")

    def _zip(self, entries: dict[str, bytes]) -> Path:
        import zipfile

        path = self.dir / "x.pet"
        with zipfile.ZipFile(path, "w") as z:
            for name, data in entries.items():
                z.writestr(name, data)
        return path

    @staticmethod
    def _png(img: Image.Image) -> bytes:
        import io

        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    def test_round_trip_keeps_the_pet_but_not_the_picture(self) -> None:
        import zipfile

        from storage import petfile

        rec = self.lib.create("Mochi", picture(), picture(), personality="sleepy", size="tiny", pixel_art=True)
        rec.position = {"x": 5.0, "y": 6.0, "screen": "A"}
        self.lib.save(rec)
        dest = self.dir / "mochi.pet"
        petfile.export_pet(self.lib, rec.id, dest)
        with zipfile.ZipFile(dest) as z:
            self.assertEqual(sorted(z.namelist()), ["cutout.png", "pet.json", "thumb.png"])
            self.assertNotIn("position", json.loads(z.read("pet.json")))
        back = petfile.import_pet(self.lib, dest)
        self.assertNotEqual(back.id, rec.id)
        self.assertEqual((back.name, back.personality, back.size, back.pixel_art), ("Mochi 2", "sleepy", "tiny", True))
        self.assertIsNone(back.position)

    def test_hostile_files_are_refused_kindly(self) -> None:
        from storage import petfile

        good_png = self._png(picture())
        cases = {
            "not a zip": None,
            "no json": {"cutout.png": good_png},
            "bad json": {"pet.json": b"{{", "cutout.png": good_png},
            "json list": {"pet.json": b"[1]", "cutout.png": good_png},
            "fake png": {"pet.json": b"{}", "cutout.png": b"GIF89a nope"},
            "empty png": {"pet.json": b"{}", "cutout.png": self._png(Image.new("RGBA", (10, 10)))},
            "jpeg inside": {"pet.json": b"{}", "cutout.png": (lambda b: (picture().convert("RGB").save(b, "JPEG"), b.getvalue())[1])(__import__("io").BytesIO())},
        }
        for label, entries in cases.items():
            with self.subTest(label):
                if entries is None:
                    path = self.dir / "x.pet"
                    path.write_bytes(b"hello")
                else:
                    path = self._zip(entries)
                with self.assertRaises(FriendlyError) as ctx:
                    petfile.import_pet(self.lib, path)
                self.assertNotIn("Traceback", ctx.exception.message)
        self.assertEqual(self.lib.list(), [])

    def test_sneaky_names_are_ignored(self) -> None:
        from storage import petfile

        path = self._zip({"pet.json": json.dumps({"name": "Sly", "personality": "evil"}).encode(),
                          "cutout.png": self._png(picture()), "../../evil.txt": b"x", "C:/Windows/x.dll": b"x",
                          "sheets/../../x.png": b"x"})
        rec = petfile.import_pet(self.lib, path)
        self.assertEqual((rec.name, rec.personality), ("Sly", "calm"))
        self.assertEqual(sorted(p.name for p in rec.folder.iterdir()), ["cutout.png", "pet.json", "thumb.png"])
        self.assertFalse((self.dir / "evil.txt").exists())

    def test_too_many_entries(self) -> None:
        from storage import petfile

        entries = {f"junk{i}.txt": b"x" for i in range(70)}
        entries.update({"pet.json": b"{}", "cutout.png": self._png(picture())})
        with self.assertRaises(FriendlyError):
            petfile.import_pet(self.lib, self._zip(entries))


class LogsTests(unittest.TestCase):
    def test_support_info_is_safe_to_share(self) -> None:
        from storage import logs

        logs.setup_logging()
        import logging

        logging.getLogger("test").info("hello from %s", Path.home() / "Pictures")
        for h in logging.getLogger().handlers:
            h.flush()
        text = logs.support_info({"Pets": 2})
        self.assertIn("PetMaker", text)
        self.assertIn("Pets: 2", text)
        self.assertIn("hello from", text)
        self.assertNotIn(str(Path.home()), text, "the user's folder name is hidden")
        self.assertTrue(paths.log_file().is_file())


if __name__ == "__main__":
    unittest.main()
