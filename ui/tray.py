"""The little icon by the clock: PetMaker's home while pets are out."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from appinfo import APP_NAME
from ui import theme


class PetTray(QSystemTrayIcon):
    def __init__(self, *, my_pets: Callable[[], None], new_pet: Callable[[], None],
                 toggle_pets: Callable[[], None], settings: Callable[[], None], quit_app: Callable[[], None]) -> None:
        super().__init__(theme.app_icon())
        self.setToolTip(APP_NAME)
        self._my_pets = my_pets
        self.menu = QMenu()
        self.my_pets_action = self._add("My Pets", my_pets, "paw")
        self.new_action = self._add("Make a new pet", new_pet, "plus")
        self.menu.addSeparator()
        self.toggle_action = self._add("Hide pets", toggle_pets, "eye-off")
        self.settings_action = self._add("Settings", settings, "gear")
        self.menu.addSeparator()
        self.quit_action = self._add("Quit PetMaker", quit_app)
        self.setContextMenu(self.menu)
        self.activated.connect(self._on_activated)

    def _add(self, text: str, fn: Callable[[], None], icon: str | None = None) -> QAction:
        action = self.menu.addAction(text)
        if icon:
            action.setIcon(theme.icon_for(icon, theme.INK, 18))
        action.triggered.connect(lambda _=False: fn())
        return action

    def set_pets_hidden(self, hidden: bool, has_pets: bool = True) -> None:
        self.toggle_action.setText("Show pets" if hidden else "Hide pets")
        self.toggle_action.setIcon(theme.icon_for("eye" if hidden else "eye-off", theme.INK, 18))
        self.toggle_action.setEnabled(has_pets)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._my_pets()

    def say(self, title: str, text: str) -> None:
        if self.isVisible() and self.supportsMessages():
            self.showMessage(title, text, theme.app_icon(), 6000)
