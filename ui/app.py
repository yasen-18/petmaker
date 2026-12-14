"""The conductor: settings, pets, the tray, and which window is open."""
from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, QPoint, Qt
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QWidget

from appinfo import APP_NAME, FriendlyError
from engine.manager import PetManager
from storage import autostart, petfile, settings as store
from storage.library import PetLibrary, PetRecord
from ui import theme, widgets
from ui.library_window import LibraryWindow, PetEditDialog
from ui.settings import SettingsWindow
from ui.tray import PetTray
from ui.wizard import WizardWindow

log = logging.getLogger(__name__)


def bring_to_front(w: QWidget) -> None:
    w.show()
    w.setWindowState((w.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
    w.raise_()
    w.activateWindow()


class PetMakerApp(QObject):
    def __init__(self, qapp: QApplication) -> None:
        super().__init__(qapp)
        self.qapp = qapp
        self.settings = store.load_settings()
        # Windows is the truth for "Start with Windows": it may have been switched off in Task Manager.
        actual = autostart.is_enabled()
        if actual != self.settings.start_with_windows:
            self.settings.start_with_windows = actual
            store.save_settings(self.settings)
        self.library = PetLibrary()
        self.manager = PetManager(self.library, self.settings, self)
        self.manager.menuRequested.connect(self._pet_menu)
        self.manager.petsChanged.connect(self._sync_tray)
        self.tray = PetTray(my_pets=self.open_library, new_pet=self.open_wizard, toggle_pets=self.toggle_pets,
                            settings=self.open_settings, quit_app=self.quit)
        self.wizard: WizardWindow | None = None
        self.library_window: LibraryWindow | None = None
        self.settings_window: SettingsWindow | None = None
        self._quitting = False
        qapp.aboutToQuit.connect(self.manager.shutdown)
        qapp.commitDataRequest.connect(lambda _manager: self.manager.save_all())  # signing out of Windows

    # ------------------------------------------------------------------ start

    def start(self, *, background: bool, picture: Path | None = None, new: bool = False) -> None:
        started = self.manager.start_running()
        log.info("restored %d pet(s)", started)
        self.tray.show()
        self._sync_tray()
        if picture is not None:
            self.open_wizard(picture)
        elif background:
            return
        elif new or not self.library.list():
            self.open_wizard()
        else:
            self.open_library()

    def handle_message(self, msg: dict) -> None:
        action = msg.get("action")
        if action == "open" and isinstance(msg.get("path"), str):
            self.open_wizard(Path(msg["path"]))
        elif action == "show":
            if self.library.list():
                self.open_library()
            else:
                self.open_wizard()

    # ------------------------------------------------------------------ windows

    def _single(self, attr: str, make) -> QWidget:
        w = getattr(self, attr)
        if w is None:
            w = make()
            w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            w.destroyed.connect(lambda _=None, a=attr: setattr(self, a, None))
            setattr(self, attr, w)
            log.info("opened %s", type(w).__name__)
        bring_to_front(w)
        return w

    def open_wizard(self, picture: Path | None = None) -> None:
        if picture is not None and Path(picture).suffix.lower() == ".pet":
            self.import_pet_file(Path(picture))
            return

        def make() -> WizardWindow:
            w = WizardWindow(self.create_pet, lambda: bool(self.library.list()))
            w.libraryRequested.connect(self.open_library)
            w.petFileChosen.connect(lambda p: self.import_pet_file(p, self.wizard))
            return w

        wizard = self._single("wizard", make)
        if picture is not None:
            wizard.load_path(Path(picture))

    def open_library(self) -> None:
        self._single("library_window", lambda: LibraryWindow(self))

    def open_settings(self) -> None:
        self._single("settings_window", lambda: SettingsWindow(self))

    # ------------------------------------------------------------------ pets

    def create_pet(self, *, name: str, personality: str, size: str, pixel_art: bool,
                   cutout: Image.Image, source: Image.Image | None = None, pixel_detail: str = "fine") -> PetRecord:
        rec = self.library.create(name, cutout, source, personality=personality, size=size,
                                  pixel_art=pixel_art, pixel_detail=pixel_detail)
        if self.manager.all_hidden:
            self.manager.set_all_visible(True)
        self.manager.spawn(rec, drop_in=True)
        if not self.settings.welcomed:
            self.settings.welcomed = True
            store.save_settings(self.settings)
            self.tray.say(f"{rec.name} is here!",
                          "Your pet lives on your desktop now. Right-click it, or click this little icon, for more.")
        log.info("created pet %s (%s, %s, %s)", rec.id, personality, size, "pixel" if pixel_art else "smooth")
        return rec

    def import_pet_file(self, path: Path, parent: QWidget | None = None) -> PetRecord | None:
        try:
            rec = petfile.import_pet(self.library, path)
        except FriendlyError as exc:
            widgets.inform(parent, "Couldn't open that pet", exc.message)
            return None
        self.manager.spawn(rec, drop_in=True)
        return rec

    def edit_pet(self, pet_id: str, parent: QWidget | None = None) -> None:
        rec = self.library.get(pet_id)
        if rec is None:
            return
        dialog = PetEditDialog(self, rec, parent)
        if dialog.exec() != QDialog.DialogCode.Accepted and dialog.cutout_changed:
            self.manager.refresh_pet(pet_id, cutout_changed=True)  # the touch-up was already saved

    def set_all_pets(self, *, size: str | None = None, personality: str | None = None) -> None:
        for rec in self.library.list():
            if size:
                rec.size = size
            if personality:
                rec.personality = personality
            self.library.save(rec)
            self.manager.refresh_pet(rec.id)

    def toggle_pets(self) -> None:
        if not self.manager.windows:
            self.open_library()
            return
        self.manager.set_all_visible(self.manager.all_hidden)
        self._sync_tray()

    def _sync_tray(self) -> None:
        self.tray.set_pets_hidden(self.manager.all_hidden, bool(self.manager.windows))

    def _pet_menu(self, pet_id: str, pos: QPoint) -> None:
        win = self.manager.windows.get(pet_id)
        rec = self.library.get(pet_id)
        if win is None or rec is None:
            return
        menu = QMenu()
        menu.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)  # above the always-on-top pet
        title = menu.addAction(theme.icon_for("paw", theme.VIOLET, 18), rec.name)
        title.setEnabled(False)
        menu.addSeparator()
        if win.controller.sleeping:
            menu.addAction(theme.icon_for("sparkle", theme.INK, 18), "Wake up").triggered.connect(win.wake)
        else:
            menu.addAction(theme.icon_for("moon", theme.INK, 18), "Put to sleep").triggered.connect(win.sleep_now)
        menu.addAction(theme.icon_for("pencil", theme.INK, 18), f"Change {rec.name}…").triggered.connect(
            lambda: self.edit_pet(pet_id))
        menu.addAction(theme.icon_for("eye-off", theme.INK, 18), f"Hide {rec.name}").triggered.connect(
            lambda: self.manager.hide_pet(pet_id))
        menu.addSeparator()
        menu.addAction(theme.icon_for("heart", theme.CORAL, 18), "My Pets").triggered.connect(self.open_library)
        menu.addAction(theme.icon_for("plus", theme.INK, 18), "Make a new pet").triggered.connect(self.open_wizard)
        menu.addAction(theme.icon_for("gear", theme.INK, 18), "Settings").triggered.connect(self.open_settings)
        menu.addSeparator()
        menu.addAction(f"Quit {APP_NAME}").triggered.connect(self.quit)
        menu.exec(pos)

    # ------------------------------------------------------------------ settings & quit

    def update_settings(self, **changes: object) -> store.AppSettings:
        s = self.settings
        if "start_with_windows" in changes:
            want = bool(changes.pop("start_with_windows"))
            if autostart.set_enabled(want):
                s.start_with_windows = want
        for key, value in changes.items():
            if hasattr(s, key):
                setattr(s, key, value)
        store.save_settings(s)
        self.manager.apply_settings(s)
        return s

    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        log.info("quitting")
        self.manager.shutdown()
        self.tray.hide()
        for w in (self.wizard, self.library_window, self.settings_window):
            if w is not None:
                w.close()
        self.qapp.quit()
