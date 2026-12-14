"""My Pets: every pet you've made, on or off the desktop, and changing one."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from appinfo import APP_NAME, FriendlyError
from engine.personality import PERSONALITIES
from storage import petfile
from storage.library import NAME_LENGTH, PetRecord
from ui import theme, widgets
from ui.editor import EditorPage
from ui.personality import PersonalityPicker
from ui.preview import DETAIL_OPTIONS, PIXEL_HINT, SIZE_OPTIONS

if TYPE_CHECKING:
    from ui.app import PetMakerApp

log = logging.getLogger(__name__)

SIZE_NAMES = dict(SIZE_OPTIONS)
PET_FILTER = "PetMaker pets (*.pet)"
COLUMNS = 3


def documents_dir() -> Path:
    docs = Path.home() / "Documents"
    return docs if docs.is_dir() else Path.home()


class Thumb(QWidget):
    def __init__(self, pixmap: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pm = pixmap
        self.setFixedSize(200, 150)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        widgets.paint_checker(p, QRectF(self.rect()), 16, 10)
        if self._pm.isNull():
            return
        size = self._pm.size().scaled(QSize(self.width() - 24, self.height() - 20), Qt.AspectRatioMode.KeepAspectRatio)
        x, y = (self.width() - size.width()) / 2, (self.height() - size.height()) / 2
        p.drawPixmap(QRectF(x, y, size.width(), size.height()).toRect(), self._pm)


class PetCard(QFrame):
    def __init__(self, rec: PetRecord, app: PetMakerApp, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.rec, self.app = rec, app
        self.setObjectName("card")
        self.setFixedSize(236, 300)
        col = QVBoxLayout(self)
        col.setContentsMargins(14, 14, 14, 12)
        col.setSpacing(6)
        thumb = QPixmap(str(app.library.thumb_path(rec)))
        col.addWidget(Thumb(thumb), 0, Qt.AlignmentFlag.AlignHCenter)
        col.addSpacing(4)
        self.name = widgets.label(rec.name, "section", wrap=False)
        col.addWidget(self.name)
        details = [PERSONALITIES[rec.personality].title, SIZE_NAMES.get(rec.size, "Medium")]
        if rec.pixel_art:
            details.append("Pixel art")
        col.addWidget(widgets.label(" · ".join(details), "small"))
        col.addStretch(1)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.switch = widgets.Toggle(app.manager.is_running(rec.id))
        self.switch.setAccessibleName(f"Show {rec.name} on the desktop")
        self.switch.setToolTip("On your desktop")
        self.switch.toggled.connect(self._toggle)
        row.addWidget(self.switch)
        row.addWidget(widgets.label("On desktop", "small", wrap=False))
        row.addStretch(1)
        edit = widgets.IconButton("pencil", f"Change {rec.name}", size=20)
        edit.clicked.connect(lambda: self.app.edit_pet(self.rec.id, self.window()))
        row.addWidget(edit)
        more = widgets.IconButton("more", "More", size=20)
        more.clicked.connect(lambda: self._more(more))
        row.addWidget(more)
        col.addLayout(row)

    def _toggle(self, on: bool) -> None:
        if on:
            self.app.manager.show_pet(self.rec.id)
        else:
            self.app.manager.hide_pet(self.rec.id)

    def _more(self, anchor: QWidget) -> None:
        menu = QMenu(self)
        win = self.app.manager.windows.get(self.rec.id)
        if win is not None:
            if win.controller.sleeping:
                menu.addAction(theme.icon_for("sparkle", theme.INK, 18), "Wake up").triggered.connect(win.wake)
            else:
                menu.addAction(theme.icon_for("moon", theme.INK, 18), "Put to sleep").triggered.connect(win.sleep_now)
        menu.addAction(theme.icon_for("export", theme.INK, 18), "Save as a file…").triggered.connect(self._export)
        menu.addSeparator()
        menu.addAction(theme.icon_for("trash", "#E5484D", 18), "Delete…").triggered.connect(self._delete)
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _export(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(self.window(), "Save your pet as a file",
                                              str(documents_dir() / f"{self.rec.name}.pet"), PET_FILTER)
        if not dest:
            return
        try:
            petfile.export_pet(self.app.library, self.rec.id, Path(dest))
        except FriendlyError as exc:
            widgets.inform(self.window(), "Couldn't save", exc.message)
            return
        widgets.inform(self.window(), "Saved!",
                       f"{self.rec.name} is saved as a file. Open it with {APP_NAME} on any computer to bring them along. "
                       "Only the cut-out is inside, not your original picture.")

    def _delete(self) -> None:
        if widgets.confirm(self.window(), f"Say goodbye to {self.rec.name}?",
                           "This removes the pet for good. The picture you made it from isn't touched.",
                           ok="Delete", cancel="Keep", danger=True):
            self.app.manager.delete_pet(self.rec.id)


class NewPetCard(QAbstractButton):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(236, 300)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setText("Make a new pet")
        self.setAccessibleName("Make a new pet")

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        hover = self.underMouse()
        pen = QPen(QColor(theme.VIOLET if hover else "#D8CCBE"), 2.5, Qt.PenStyle.DashLine)
        pen.setDashPattern([4, 3])
        p.setPen(pen)
        p.setBrush(QColor(theme.VIOLET_TINT if hover else theme.CREAM))
        p.drawRoundedRect(r, 20, 20)
        c = QRectF(r.center().x() - 32, r.center().y() - 52, 64, 64)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.VIOLET))
        p.drawEllipse(c)
        theme.paint_icon(p, "plus", c.adjusted(16, 16, -16, -16), "white")
        p.setPen(QColor(theme.INK))
        p.setFont(theme.font(16, QFont.Weight.DemiBold))
        p.drawText(QRectF(r.x(), c.bottom() + 14, r.width(), 26), Qt.AlignmentFlag.AlignCenter, "Make a new pet")

    def enterEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(e)


class LibraryWindow(QWidget):
    def __init__(self, app: PetMakerApp, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setObjectName("window")
        self.setWindowTitle(f"{APP_NAME} – My Pets")
        self.setWindowIcon(theme.app_icon())
        self.setMinimumSize(830, 560)
        self.resize(860, 680)
        col = QVBoxLayout(self)
        col.setContentsMargins(40, 32, 40, 24)
        col.setSpacing(6)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.addWidget(widgets.label("My Pets", "title"))
        self.subtitle = widgets.label("", "subtitle")
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 1)
        imp = widgets.SecondaryButton("Open a pet file", icon="import")
        imp.clicked.connect(self._import)
        head.addWidget(imp, 0, Qt.AlignmentFlag.AlignTop)
        gear = widgets.IconButton("gear", "Settings", size=24)
        gear.clicked.connect(self.app.open_settings)
        head.addWidget(gear, 0, Qt.AlignmentFlag.AlignTop)
        col.addLayout(head)
        col.addSpacing(16)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        col.addWidget(self.scroller, 1)
        self.app.manager.petsChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        holder = QWidget()
        grid = QGridLayout(holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        new = NewPetCard()
        new.clicked.connect(lambda: self.app.open_wizard())
        grid.addWidget(new, 0, 0)
        self.cards: list[PetCard] = []
        pets = self.app.library.list()
        for i, rec in enumerate(pets, start=1):
            card = PetCard(rec, self.app)
            self.cards.append(card)
            grid.addWidget(card, i // COLUMNS, i % COLUMNS)
        grid.setColumnStretch(COLUMNS, 1)
        grid.setRowStretch(len(pets) // COLUMNS + 1, 1)
        self.scroller.setWidget(holder)
        out = sum(1 for r in pets if self.app.manager.is_running(r.id))
        if not pets:
            self.subtitle.setText("No pets yet. Make your first one!")
        else:
            self.subtitle.setText(f"{len(pets)} pet{'s' if len(pets) != 1 else ''}, {out} on your desktop. "
                                  "Right-click a pet on the desktop for more.")

    def _import(self) -> None:
        src, _ = QFileDialog.getOpenFileName(self, "Open a pet file", str(documents_dir()), PET_FILTER)
        if src:
            self.app.import_pet_file(Path(src), self)


class TouchUpDialog(QDialog):
    def __init__(self, picture: Image.Image, cut: Image.Image, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Touch up the picture")
        self.setMinimumSize(860, 640)
        self.result_image: Image.Image | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        self.editor = EditorPage()
        self.editor.load(picture, cut)
        self.editor.done.connect(self._done)
        self.editor.cancelled.connect(self.reject)
        col.addWidget(self.editor)

    def _done(self, img: Image.Image) -> None:
        self.result_image = img
        self.accept()


class PetEditDialog(QDialog):
    """Change a pet: name, personality, size, pixel look, direction, and the cut-out."""

    def __init__(self, app: PetMakerApp, rec: PetRecord, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app, self.rec = app, rec
        self.cutout_changed = False
        self.setWindowTitle(f"Change {rec.name}")
        self.setMinimumWidth(940)
        row = QHBoxLayout(self)
        row.setContentsMargins(28, 28, 28, 24)
        row.setSpacing(28)

        left = QVBoxLayout()
        self.preview = widgets.PetPreview()
        self.preview.setFixedSize(280, 320)
        self.preview.set_cutout(app.library.load_cutout(rec))
        self.preview.set_size(rec.size)
        self.preview.set_pixel_art(rec.pixel_art, rec.pixel_detail)
        self.preview.set_faces_left(rec.faces_left)
        left.addWidget(self.preview)
        self.touch = widgets.SecondaryButton("Touch up the picture", icon="brush")
        self.touch.setEnabled(app.library.can_touch_up(rec))
        if not self.touch.isEnabled():
            self.touch.setToolTip("This pet was made without keeping its picture.")
        self.touch.clicked.connect(self._touch_up)
        left.addWidget(self.touch)
        left.addStretch(1)
        row.addLayout(left)

        form = QVBoxLayout()
        form.setSpacing(8)
        form.addWidget(widgets.label("Name", "section"))
        self.name = QLineEdit(rec.name)
        self.name.setMaxLength(NAME_LENGTH)
        form.addWidget(self.name)
        form.addSpacing(8)
        form.addWidget(widgets.label("Personality", "section"))
        self.picker = PersonalityPicker(rec.personality)
        form.addWidget(self.picker)
        form.addSpacing(8)
        form.addWidget(widgets.label("Size on your desktop", "section"))
        self.size_choice = widgets.Segmented(SIZE_OPTIONS, rec.size)
        self.size_choice.changed.connect(self.preview.set_size)
        form.addWidget(self.size_choice)
        self.pixel = widgets.ToggleRow("Pixel-art look", PIXEL_HINT, rec.pixel_art)
        self.pixel.toggled.connect(self._pixel_changed)
        form.addWidget(self.pixel)
        self.detail_label = widgets.label("Pixel detail", "small")
        form.addWidget(self.detail_label)
        self.detail = widgets.Segmented(DETAIL_OPTIONS, rec.pixel_detail)
        self.detail.changed.connect(lambda _key: self._pixel_changed(self.pixel.isChecked()))
        form.addWidget(self.detail)
        self._pixel_changed(rec.pixel_art)
        self.turn = widgets.ToggleRow("Turn around", "Use this if your pet seems to walk backwards", rec.faces_left)
        self.turn.toggled.connect(self.preview.set_faces_left)
        form.addWidget(self.turn)
        form.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = widgets.SecondaryButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save = widgets.PrimaryButton("Save")
        self.save.setDefault(True)
        self.save.clicked.connect(self._save)
        buttons.addWidget(self.save)
        form.addLayout(buttons)
        row.addLayout(form, 1)

    def _pixel_changed(self, on: bool) -> None:
        self.preview.set_pixel_art(on, self.detail.value() or "fine")
        self.detail_label.setVisible(on)
        self.detail.setVisible(on)

    def _touch_up(self) -> None:
        pair = self.app.library.load_edit_pair(self.rec)
        if pair is None:
            widgets.inform(self, "Can't touch up", "I don't have the original picture for this pet any more.")
            return
        dialog = TouchUpDialog(*pair, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_image is not None:
            if self.app.library.update_cutout(self.rec, dialog.result_image):
                self.cutout_changed = True
                self.preview.set_cutout(self.app.library.load_cutout(self.rec))

    def _save(self) -> None:
        rec = self.rec
        wanted = self.name.text().strip()
        if wanted and wanted != rec.name:
            rec.name = self.app.library.unique_name(wanted, ignore_id=rec.id)
        rec.personality = self.picker.value()
        rec.size = self.size_choice.value() or rec.size
        rec.pixel_art = self.pixel.isChecked()
        rec.pixel_detail = self.detail.value() or rec.pixel_detail
        rec.faces_left = self.turn.isChecked()
        if not self.app.library.save(rec):
            widgets.inform(self, "Couldn't save", "I couldn't save the changes. Please try again.")
            return
        self.app.manager.refresh_pet(rec.id, cutout_changed=self.cutout_changed)
        self.accept()
