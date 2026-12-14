"""Wizard step 3: see the cut-out alive, pick a size, maybe the pixel look."""
from __future__ import annotations

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ui import widgets

SIZE_OPTIONS = [("tiny", "Tiny"), ("small", "Small"), ("medium", "Medium"), ("large", "Large")]
DETAIL_OPTIONS = [("fine", "Fine"), ("normal", "Normal"), ("chunky", "Chunky")]
PIXEL_HINT = "Crisp pixels, like a retro game"


class PreviewPage(QWidget):
    accepted = Signal()
    fixRequested = Signal()
    anotherRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(32, 32, 40, 28)
        row.setSpacing(32)
        self.preview = widgets.PetPreview()
        self.preview.setAccessibleName("Live preview of your pet")
        row.addWidget(self.preview, 1)

        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(widgets.label("Here's your pet!", "title"))
        side.addWidget(widgets.label("It already breathes and watches your mouse. Does the cut-out look right?", "subtitle"))
        side.addSpacing(14)
        side.addWidget(widgets.label("Size on your desktop", "section"))
        self.size_choice = widgets.Segmented(SIZE_OPTIONS, "medium")
        self.size_choice.changed.connect(self.preview.set_size)
        side.addWidget(self.size_choice)
        side.addSpacing(6)
        self.pixel = widgets.ToggleRow("Pixel-art look", PIXEL_HINT)
        self.pixel.toggled.connect(self._pixel_changed)
        side.addWidget(self.pixel)
        self.detail_label = widgets.label("Pixel detail", "small")
        side.addWidget(self.detail_label)
        self.detail = widgets.Segmented(DETAIL_OPTIONS, "fine")
        self.detail.changed.connect(lambda _key: self._pixel_changed(self.pixel.isChecked()))
        side.addWidget(self.detail)
        self.banner = widgets.Banner()
        self.banner.hide()
        side.addWidget(self.banner)
        side.addStretch(1)
        self.ok = widgets.PrimaryButton("Looks good")
        self.ok.clicked.connect(self.accepted)
        side.addWidget(self.ok)
        self.fix = widgets.SecondaryButton("Fix the cut-out", icon="brush")
        self.fix.clicked.connect(self.fixRequested)
        side.addWidget(self.fix)
        self.another = widgets.LinkButton("Try another picture")
        self.another.clicked.connect(self.anotherRequested)
        side.addWidget(self.another, 0, Qt.AlignmentFlag.AlignHCenter)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(340)
        row.addWidget(holder)

    def set_pet(self, cutout: Image.Image, notes: list[str] | None = None) -> None:
        self.preview.set_cutout(cutout)
        self.preview.set_size(self.size_choice.value())
        self._pixel_changed(self.pixel.isChecked())
        if notes:
            self.banner.show_message(" ".join(notes), "info")
        else:
            self.banner.hide()
        self.ok.setFocus()

    def reset_choices(self, pixel_art: bool = True) -> None:
        self.size_choice.set_value("medium")
        self.detail.set_value("fine")
        self.pixel.setChecked(pixel_art)
        self._pixel_changed(pixel_art)

    def _pixel_changed(self, on: bool) -> None:
        self.preview.set_pixel_art(on, self.pixel_detail())
        self.detail_label.setVisible(on)
        self.detail.setVisible(on)

    def pixel_detail(self) -> str:
        return self.detail.value() or "fine"

    def size_key(self) -> str:
        return self.size_choice.value() or "medium"

    def pixel_art(self) -> bool:
        return self.pixel.isChecked()
