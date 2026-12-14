"""Touch-up brush: paint with Keep to bring parts back, Erase to remove them.

The canvas edits the cut-out directly. "Keep" paints with a pen whose brush
is the original picture, so it restores the real pixels under the stroke;
"Erase" clears them. Removed parts stay faintly visible, so you can see what
to bring back. Works at <= 1024 px, the size pets are stored at anyway.
"""
from __future__ import annotations

import logging

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QSlider, QVBoxLayout, QWidget

from imaging import cutout as cutting
from imaging.convert import pil_to_qimage, qimage_to_pil
from ui import theme, widgets

log = logging.getLogger(__name__)

WORK_SIDE = 1024
UNDO_STEPS = 20
TIP = "Paint with Keep to bring parts of your character back, and Erase to remove what shouldn't be there."
NOTHING_KEPT = "There's nothing left to keep yet. Paint with Keep over your character."


def _fit_pair(original: Image.Image, cut: Image.Image) -> tuple[Image.Image, Image.Image]:
    if cut.size != original.size:
        cut = cut.resize(original.size, Image.Resampling.LANCZOS)
    if max(original.size) > WORK_SIDE:
        s = WORK_SIDE / max(original.size)
        size = (max(1, round(original.width * s)), max(1, round(original.height * s)))
        original = original.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
        cut = cut.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    return original.convert("RGBA"), cut.convert("RGBA")


class MaskCanvas(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Picture to touch up")
        self.original: QImage | None = None
        self.kept: QImage | None = None
        self._start: QImage | None = None
        self.mode = "erase"
        self.brush = 36  # on-screen px
        self._undo: list[QImage] = []
        self._last: QPointF | None = None
        self._mouse: QPointF | None = None

    # -- data ------------------------------------------------------------------

    def load(self, original: Image.Image, cut: Image.Image) -> None:
        fmt = QImage.Format.Format_ARGB32_Premultiplied
        self.original = pil_to_qimage(original).convertToFormat(fmt)
        self.kept = pil_to_qimage(cut).convertToFormat(fmt)
        self._start = QImage(self.kept)
        self._undo.clear()
        self.update()

    def result(self) -> Image.Image | None:
        return None if self.kept is None else qimage_to_pil(self.kept)

    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> None:
        if self._undo:
            self.kept = self._undo.pop()
            self.update()
            self.changed.emit()

    def start_over(self) -> None:
        if self._start is not None and self.kept is not None:
            self._push()
            self.kept = QImage(self._start)
            self.update()
            self.changed.emit()

    def _push(self) -> None:
        if self.kept is not None:
            self._undo.append(QImage(self.kept))
            del self._undo[:-UNDO_STEPS]

    # -- geometry --------------------------------------------------------------

    def _target(self) -> QRectF:
        if self.kept is None:
            return QRectF()
        r = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        w, h = self.kept.width(), self.kept.height()
        s = min(r.width() / w, r.height() / h)
        return QRectF(r.center().x() - w * s / 2, r.center().y() - h * s / 2, w * s, h * s)

    def _image_per_screen(self) -> float:
        t = self._target()
        return self.kept.width() / t.width() if self.kept is not None and t.width() > 0 else 1.0

    def _to_image(self, pos: QPointF) -> QPointF:
        t = self._target()
        k = self._image_per_screen()
        return QPointF((pos.x() - t.x()) * k, (pos.y() - t.y()) * k)

    # -- painting strokes ------------------------------------------------------

    def stroke(self, a: QPointF, b: QPointF) -> None:
        """Paint one segment in image coordinates with the current brush."""
        if self.kept is None or self.original is None:
            return
        width = max(1.0, self.brush * self._image_per_screen())
        p = QPainter(self.kept)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.mode == "keep":
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            pen = QPen(QBrush(self.original), width)
        else:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            pen = QPen(QColor("black"), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        if a == b:
            p.drawPoint(a)
        else:
            p.drawLine(a, b)
        p.end()
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self.kept is None:
            return
        self._push()
        self._last = self._to_image(event.position())
        self.stroke(self._last, self._last)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._mouse = event.position()
        if self._last is not None and event.buttons() & Qt.MouseButton.LeftButton:
            pt = self._to_image(event.position())
            self.stroke(self._last, pt)
            self._last = pt
        else:
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._last is not None:
            self._last = None
            self.changed.emit()

    def leaveEvent(self, _e) -> None:  # noqa: N802
        self._mouse = None
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.kept is None or self.original is None:
            return
        t = self._target()
        widgets.paint_checker(p, t, 6, 10)
        p.setOpacity(0.25)  # what was removed, faintly
        p.drawImage(t, self.original)
        p.setOpacity(1.0)
        p.drawImage(t, self.kept)
        if self._mouse is not None:
            color = QColor(theme.VIOLET if self.mode == "keep" else theme.CORAL)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 220), 3))
            p.drawEllipse(self._mouse, self.brush / 2, self.brush / 2)
            p.setPen(QPen(color, 1.6))
            p.drawEllipse(self._mouse, self.brush / 2, self.brush / 2)


class EditorPage(QWidget):
    done = Signal(object)  # PIL.Image (RGBA), the touched-up cut-out
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(32, 24, 32, 24)
        col.setSpacing(10)
        col.addWidget(widgets.label("Touch up the cut-out", "title"))
        self.banner = widgets.Banner(TIP)
        col.addWidget(self.banner)

        tools = QHBoxLayout()
        tools.setSpacing(12)
        self.mode = widgets.Segmented([("keep", "Keep"), ("erase", "Erase")], "erase")
        self.mode.button("keep").setIcon(theme.icon_for("brush", theme.VIOLET, 18))
        self.mode.button("erase").setIcon(theme.icon_for("eraser", theme.CORAL, 18))
        self.mode.changed.connect(self._set_mode)
        tools.addWidget(self.mode)
        tools.addSpacing(12)
        tools.addWidget(widgets.label("Brush size", "small", wrap=False))
        self.brush_size = QSlider(Qt.Orientation.Horizontal)
        self.brush_size.setRange(6, 120)
        self.brush_size.setValue(36)
        self.brush_size.setFixedWidth(160)
        self.brush_size.setAccessibleName("Brush size")
        self.brush_size.valueChanged.connect(self._set_size)
        tools.addWidget(self.brush_size)
        tools.addStretch(1)
        self.undo_button = widgets.SecondaryButton("Undo", icon="undo")
        self.undo_button.clicked.connect(self._undo)
        tools.addWidget(self.undo_button)
        self.start_over = widgets.LinkButton("Start over")
        self.start_over.clicked.connect(lambda: self.canvas.start_over())
        tools.addWidget(self.start_over)
        col.addLayout(tools)

        self.canvas = MaskCanvas()
        self.canvas.changed.connect(self._refresh)
        col.addWidget(self.canvas, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.cancel = widgets.SecondaryButton("Cancel")
        self.cancel.clicked.connect(self.cancelled)
        bottom.addWidget(self.cancel)
        self.ok = widgets.PrimaryButton("Done")
        self.ok.clicked.connect(self._done)
        bottom.addWidget(self.ok)
        col.addLayout(bottom)

        for keys, fn in (
            (QKeySequence(QKeySequence.StandardKey.Undo), self._undo),
            (QKeySequence("["), lambda: self.brush_size.setValue(self.brush_size.value() - 6)),
            (QKeySequence("]"), lambda: self.brush_size.setValue(self.brush_size.value() + 6)),
            (QKeySequence("K"), lambda: self._pick("keep")),
            (QKeySequence("E"), lambda: self._pick("erase")),
        ):
            QShortcut(keys, self).activated.connect(fn)
        self._refresh()

    def load(self, original: Image.Image, cut: Image.Image, message: str | None = None) -> None:
        original, cut = _fit_pair(original, cut)
        self.canvas.load(original, cut)
        self.banner.show_message(message or TIP, "warn" if message else "info")
        self._pick("keep" if message else "erase")
        self._refresh()

    def _pick(self, mode: str) -> None:
        self.mode.set_value(mode)
        self._set_mode(mode)

    def _set_mode(self, mode: str) -> None:
        self.canvas.mode = mode
        self.canvas.update()

    def _set_size(self, value: int) -> None:
        self.canvas.brush = value
        self.canvas.update()

    def _undo(self) -> None:
        self.canvas.undo()

    def _refresh(self) -> None:
        self.undo_button.setEnabled(self.canvas.can_undo())

    def result(self) -> Image.Image | None:
        img = self.canvas.result()
        if img is None:
            return None
        img = cutting.clean_alpha(img)
        return img if img.getchannel("A").point(lambda v: 255 if v >= 128 else 0).getbbox() else None

    def _done(self) -> None:
        img = self.result()
        if img is None:
            self.banner.show_message(NOTHING_KEPT, "warn")
            self._pick("keep")
            return
        self.done.emit(img)
