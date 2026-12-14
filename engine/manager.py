"""Owns the running pets: starts them, saves where they stand, applies
settings, and steps aside while a fullscreen app is in front."""
from __future__ import annotations

import logging
import random

from PySide6.QtCore import QObject, QPoint, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from engine import personality, winapi
from engine.pet_window import EngineOptions, PetLook, PetWindow
from storage.library import PetLibrary, PetRecord
from storage.settings import AppSettings

log = logging.getLogger(__name__)

FULLSCREEN_POLL_MS = 1500
SAVE_DELAY_MS = 800


def look_for(rec: PetRecord) -> PetLook:
    return PetLook(rec.name, rec.height_px, rec.pixel_art, rec.pixel_grid, rec.faces_left)


class PetManager(QObject):
    petsChanged = Signal()
    menuRequested = Signal(str, QPoint)  # pet_id, global position

    def __init__(self, library: PetLibrary, settings: AppSettings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.library = library
        self.settings = settings
        self.windows: dict[str, PetWindow] = {}
        self._pending: dict[str, dict] = {}
        self._hidden = False  # the tray's "Hide pets"
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.flush_positions)
        self._watch = QTimer(self)
        self._watch.timeout.connect(self._check_fullscreen)
        self._watch.start(FULLSCREEN_POLL_MS)

    # ------------------------------------------------------------------ pets

    def options(self) -> EngineOptions:
        s = self.settings
        return EngineOptions(s.always_on_top, s.quiet_mode, s.sounds, s.speech_bubbles, list(s.bubble_lines))

    def start_running(self) -> int:
        """Show every pet that was on the desktop last time. One bad pet never stops the rest."""
        started = 0
        for rec in self.library.list():
            if rec.running and self.spawn(rec, drop_in=False) is not None:
                started += 1
        return started

    def spawn(self, rec: PetRecord, drop_in: bool = True) -> PetWindow | None:
        if rec.id in self.windows:
            return self.windows[rec.id]
        try:
            cutout = self.library.load_cutout(rec)
            if cutout is None:
                return None
            position = rec.position if not drop_in else None
            win = PetWindow(rec.id, cutout, look_for(rec), personality.get(rec.personality), self.options(),
                            position=position or self._free_spot(rec), rng=random.Random())
            win.settled.connect(self._on_settled)
            win.menuRequested.connect(self.menuRequested)
            self.windows[rec.id] = win
            win.start(drop_in=drop_in)
            if not rec.running:
                rec.running = True
                self.library.save(rec)
            self.petsChanged.emit()
            return win
        except Exception:  # noqa: BLE001 - a pet that can't start is skipped, not fatal
            log.exception("could not start pet %s", rec.id)
            self.windows.pop(rec.id, None)
            return None

    def _free_spot(self, rec: PetRecord) -> dict | None:
        """Bottom-right of the main screen, moved left past pets already standing there."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return None
        g = screen.availableGeometry()
        step = rec.height_px * 1.1 + 24.0
        x = g.x() + g.width() - rec.height_px * 0.6 - 24.0
        taken = [w.controller.foot[0] for w in self.windows.values()]
        while any(abs(x - t) < step * 0.8 for t in taken) and x - step > g.x():
            x -= step
        return {"x": x, "y": float(g.y() + g.height()), "screen": screen.name()}

    def show_pet(self, pet_id: str) -> None:
        rec = self.library.get(pet_id)
        if rec is not None:
            self.spawn(rec, drop_in=True)

    def hide_pet(self, pet_id: str) -> None:
        win = self.windows.pop(pet_id, None)
        rec = self.library.get(pet_id)
        if win is not None:
            if rec is not None:
                rec.position = win.feet_position()
            win.dispose()
        self._pending.pop(pet_id, None)
        if rec is not None:
            rec.running = False
            self.library.save(rec)
        self.petsChanged.emit()

    def delete_pet(self, pet_id: str) -> bool:
        win = self.windows.pop(pet_id, None)
        if win is not None:
            win.dispose()
        self._pending.pop(pet_id, None)
        ok = self.library.delete(pet_id)
        self.petsChanged.emit()
        return ok

    def refresh_pet(self, pet_id: str, cutout_changed: bool = False) -> None:
        """Apply a renamed/resized/re-personalised record to its running window."""
        win = self.windows.get(pet_id)
        rec = self.library.get(pet_id)
        if win is None or rec is None:
            self.petsChanged.emit()
            return
        cutout = self.library.load_cutout(rec) if cutout_changed else None
        win.set_look(look_for(rec), cutout)
        win.set_personality(personality.get(rec.personality))
        self.petsChanged.emit()

    def sleep_all(self) -> None:
        for win in self.windows.values():
            win.sleep_now()

    def wake_all(self) -> None:
        for win in self.windows.values():
            win.wake()

    def is_running(self, pet_id: str) -> bool:
        return pet_id in self.windows

    # ------------------------------------------------------------------ settings

    def apply_settings(self, settings: AppSettings) -> None:
        self.settings = settings
        options = self.options()
        for win in self.windows.values():
            win.set_options(options)
        if not settings.fullscreen_friendly:
            for win in self.windows.values():
                win.set_paused(False)

    def set_all_visible(self, visible: bool) -> None:
        """Tray "Show/Hide pets": a quick hide that keeps everything as it is."""
        for win in self.windows.values():
            win.set_paused(not visible)
        self._hidden = not visible

    @property
    def all_hidden(self) -> bool:
        return bool(self.windows) and all(w.paused for w in self.windows.values())

    def _check_fullscreen(self) -> None:
        if not self.windows or self._hidden:
            return
        monitor = winapi.fullscreen_monitor() if self.settings.fullscreen_friendly else None
        for win in self.windows.values():
            # A hidden (paused) window keeps its handle and place, so this still answers.
            here = winapi.window_monitor(int(win.winId())) if monitor is not None else None
            win.set_paused(monitor is not None and here == monitor)

    # ------------------------------------------------------------------ positions

    def _on_settled(self, pet_id: str, position: dict) -> None:
        self._pending[pet_id] = position
        self._save_timer.start(SAVE_DELAY_MS)

    def flush_positions(self) -> None:
        pending, self._pending = self._pending, {}
        for pet_id, position in pending.items():
            rec = self.library.get(pet_id)
            if rec is not None:
                rec.position = position
                self.library.save(rec)

    def save_all(self) -> None:
        """Remember where every pet stands (on quit)."""
        for pet_id, win in self.windows.items():
            self._pending[pet_id] = win.feet_position()
        self.flush_positions()

    def shutdown(self) -> None:
        self._watch.stop()
        self.save_all()
        for win in list(self.windows.values()):
            win.dispose()
        self.windows.clear()
