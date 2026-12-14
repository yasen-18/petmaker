"""Wizard step 1: drop a picture."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ui import widgets


class WelcomePage(QWidget):
    fileChosen = Signal(Path)
    imageChosen = Signal(QImage)
    libraryRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(48, 40, 48, 32)
        col.setSpacing(8)
        col.addWidget(widgets.label("Make a desktop pet", "title"))
        col.addWidget(widgets.label(
            "Pick a picture of a character, an animal or a toy. I'll cut it out and bring it to life.", "subtitle"))
        col.addSpacing(18)
        self.drop = widgets.DropZone()
        self.drop.fileChosen.connect(self.fileChosen)
        self.drop.imageChosen.connect(self.imageChosen)
        col.addWidget(self.drop, 1)
        col.addSpacing(12)
        self.banner = widgets.Banner(kind="warn")
        self.banner.hide()
        col.addWidget(self.banner)
        row = QHBoxLayout()
        row.addWidget(widgets.label("Tip: pictures with one clear character work best.", "small", wrap=False))
        row.addStretch(1)
        self.library_link = widgets.LinkButton("See my pets")
        self.library_link.clicked.connect(self.libraryRequested)
        row.addWidget(self.library_link, 0, Qt.AlignmentFlag.AlignRight)
        col.addLayout(row)

    def show_problem(self, text: str) -> None:
        self.banner.show_message(text, "warn")

    def clear_problem(self) -> None:
        self.banner.hide()

    def set_has_pets(self, has: bool) -> None:
        self.library_link.setVisible(has)
