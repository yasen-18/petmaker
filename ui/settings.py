"""Settings, in plain words. Every change applies at once (no Save button)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QPlainTextEdit, QScrollArea, QVBoxLayout, QWidget

from appinfo import APP_NAME, VERSION
from storage import logs, settings as store
from ui import theme, widgets
from ui.personality import ORDER
from ui.preview import SIZE_OPTIONS

if TYPE_CHECKING:
    from ui.app import PetMakerApp

OFFLINE = (f"{APP_NAME} works completely offline. There are no accounts, nothing is tracked, and it never "
           "connects to the internet. Your pictures never leave this computer.")
BEHAVIOUR_OPTIONS = [(k, k.capitalize()) for k in ORDER]


class LinesDialog(QDialog):
    def __init__(self, lines: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("What your pets say")
        self.setMinimumSize(480, 420)
        col = QVBoxLayout(self)
        col.setContentsMargins(28, 24, 28, 24)
        col.addWidget(widgets.label("What your pets say", "section"))
        col.addWidget(widgets.label("One line each. Your pets pick one now and then.", "small"))
        self.edit = QPlainTextEdit("\n".join(lines))
        col.addWidget(self.edit, 1)
        row = QHBoxLayout()
        reset = widgets.LinkButton("Use the starter lines")
        reset.clicked.connect(lambda: self.edit.setPlainText("\n".join(store.DEFAULT_LINES)))
        row.addWidget(reset)
        row.addStretch(1)
        cancel = widgets.SecondaryButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        ok = widgets.PrimaryButton("Save")
        ok.clicked.connect(self.accept)
        row.addWidget(ok)
        col.addLayout(row)

    def lines(self) -> list[str]:
        cleaned = store.from_dict({"bubble_lines": self.edit.toPlainText().splitlines()}).bubble_lines
        return cleaned or list(store.DEFAULT_LINES)


class SettingsWindow(QWidget):
    def __init__(self, app: PetMakerApp, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setObjectName("window")
        self.setWindowTitle(f"{APP_NAME} – Settings")
        self.setWindowIcon(theme.app_icon())
        self.setMinimumSize(620, 600)
        self.resize(660, 760)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        col = QVBoxLayout(body)
        col.setContentsMargins(40, 32, 40, 32)
        col.setSpacing(4)
        s = app.settings
        col.addWidget(widgets.label("Settings", "title"))
        col.addSpacing(12)

        col.addWidget(widgets.label("How pets behave", "section"))
        self.quiet = self._row(col, "Quiet mode", "Pets just breathe and look around. No walking or hopping.",
                               s.quiet_mode, "quiet_mode")
        self.on_top = self._row(col, "Always on top", "Pets stay in front of your windows.", s.always_on_top, "always_on_top")
        self.fullscreen = self._row(col, "Step aside for fullscreen", "Pets hide while a game or video fills the screen.",
                                    s.fullscreen_friendly, "fullscreen_friendly")
        self.autostart = self._row(col, "Start with Windows", f"{APP_NAME} opens quietly when you sign in.",
                                   s.start_with_windows, "start_with_windows")
        col.addSpacing(16)

        col.addWidget(widgets.label("All pets at once", "section"))
        col.addWidget(widgets.label("Change every pet together. You can still change one pet in My Pets.", "small"))
        col.addSpacing(6)
        size_row = QHBoxLayout()
        size_row.addWidget(widgets.label("Size", wrap=False))
        size_row.addStretch(1)
        self.size_choice = widgets.Segmented(SIZE_OPTIONS, None)
        self.size_choice.changed.connect(lambda k: self.app.set_all_pets(size=k))
        size_row.addWidget(self.size_choice)
        col.addLayout(size_row)
        col.addSpacing(6)
        beh_row = QHBoxLayout()
        beh_row.addWidget(widgets.label("Behaviour", wrap=False))
        beh_row.addStretch(1)
        self.behaviour = widgets.Segmented(BEHAVIOUR_OPTIONS, None)
        self.behaviour.changed.connect(lambda k: self.app.set_all_pets(personality=k))
        beh_row.addWidget(self.behaviour)
        col.addLayout(beh_row)
        col.addSpacing(16)

        col.addWidget(widgets.label("Extras", "section"))
        self.bubbles = self._row(col, "Speech bubbles", "Now and then a pet says something kind.", s.speech_bubbles,
                                 "speech_bubbles")
        lines = widgets.LinkButton("Change what they say")
        lines.clicked.connect(self._edit_lines)
        col.addWidget(lines, 0, Qt.AlignmentFlag.AlignLeft)
        self.sounds = self._row(col, "Soft sounds", "A tiny pop when you click a pet. Off in quiet mode.", s.sounds, "sounds")
        col.addSpacing(16)

        col.addWidget(widgets.hline())
        col.addSpacing(12)
        col.addWidget(widgets.label(f"About {APP_NAME}", "section"))
        col.addWidget(widgets.label(f"Version {VERSION}", "small"))
        col.addSpacing(4)
        self.offline = widgets.Banner(OFFLINE)
        col.addWidget(self.offline)
        col.addSpacing(8)
        about = QHBoxLayout()
        self.copy = widgets.SecondaryButton("Copy support info")
        self.copy.setToolTip("Copies details that help someone fix a problem. Paste them into an email.")
        self.copy.clicked.connect(self._copy_support)
        about.addWidget(self.copy)
        folder = widgets.LinkButton("Open the log folder")
        folder.clicked.connect(logs.open_logs_folder)
        about.addWidget(folder)
        about.addStretch(1)
        col.addLayout(about)
        col.addStretch(1)
        self.app.manager.petsChanged.connect(self.refresh_all_pets)
        self.refresh_all_pets()

    def _row(self, col: QVBoxLayout, title: str, hint: str, checked: bool, key: str) -> widgets.ToggleRow:
        row = widgets.ToggleRow(title, hint, checked)
        row.toggled.connect(lambda on, k=key: self._changed(k, on))
        col.addWidget(row)
        return row

    def _changed(self, key: str, on: bool) -> None:
        actual = self.app.update_settings(**{key: on})
        if key == "start_with_windows" and actual.start_with_windows != on:
            self.autostart.setChecked(actual.start_with_windows)
            widgets.inform(self, "Couldn't change that", "Windows didn't let me change this setting right now.")

    def refresh_all_pets(self) -> None:
        pets = self.app.library.list()
        sizes = {r.size for r in pets}
        moods = {r.personality for r in pets}
        self.size_choice.set_value(sizes.pop() if len(sizes) == 1 else None)
        self.behaviour.set_value(moods.pop() if len(moods) == 1 else None)
        self.size_choice.setEnabled(bool(pets))
        self.behaviour.setEnabled(bool(pets))

    def _edit_lines(self) -> None:
        dialog = LinesDialog(self.app.settings.bubble_lines, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.app.update_settings(bubble_lines=dialog.lines())

    def _copy_support(self) -> None:
        extra = {"Pets": len(self.app.library.list()), "On the desktop": len(self.app.manager.windows),
                 "Settings": {k: v for k, v in vars(self.app.settings).items() if k != "bubble_lines"}}
        QApplication.clipboard().setText(logs.support_info(extra))
        self.copy.setText("Copied!")
        QTimer.singleShot(2000, self.copy, lambda: self.copy.setText("Copy support info"))  # dies with the button
