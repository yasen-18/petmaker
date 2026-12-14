"""Wizard step 2: a moment of friendly waiting while the picture is cut out."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ui import widgets

MESSAGES = (
    "Finding your character…",
    "Snipping carefully around the edges…",
    "Tidying up the corners…",
    "Almost there…",
)


class ProcessingPage(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(48, 40, 48, 40)
        col.addStretch(1)
        self.spinner = widgets.Spinner()
        col.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        col.addSpacing(16)
        self.title = widgets.label(MESSAGES[0], "title")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(self.title)
        self.sub = widgets.label("This only takes a few seconds.", "subtitle")
        self.sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(self.sub)
        col.addStretch(2)
        self._i = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next)

    def start(self) -> None:
        self._i = 0
        self.title.setText(MESSAGES[0])
        self._timer.start(1100)

    def stop(self) -> None:
        self._timer.stop()

    def _next(self) -> None:
        self._i = min(self._i + 1, len(MESSAGES) - 1)
        self.title.setText(MESSAGES[self._i])
