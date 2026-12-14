"""Reusable pieces with PetMaker's look: buttons, switches, the drop zone,
the live pet preview, banners and small dialogs."""
from __future__ import annotations

import logging
import math
import random
import time
from pathlib import Path

from PIL import Image
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from engine import personality
from engine.controller import PetController
from engine.pose import Pose, World
from engine.renderer import PetSprite
from storage.library import pixel_rows
from ui import theme

log = logging.getLogger(__name__)

PICTURE_FILTER = "Pictures (*.png *.jpg *.jpeg *.webp *.gif *.bmp);;All files (*.*)"


# ----------------------------------------------------------------- buttons

class PrimaryButton(QPushButton):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("primary")
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class SecondaryButton(QPushButton):
    def __init__(self, text: str, parent: QWidget | None = None, icon: str | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("secondary")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if icon:
            self.setIcon(theme.icon_for(icon, theme.INK, 20))
            self.setIconSize(QSize(20, 20))


class LinkButton(QPushButton):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("link")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)


class DangerButton(QPushButton):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("danger")
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class IconButton(QToolButton):
    def __init__(self, icon: str, tooltip: str, parent: QWidget | None = None, color: str = theme.INK, size: int = 22) -> None:
        super().__init__(parent)
        self.setIcon(theme.icon_for(icon, color, size))
        self.setIconSize(QSize(size, size))
        self.setToolTip(tooltip)
        self.setAccessibleName(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


def label(text: str, kind: str = "", parent: QWidget | None = None, wrap: bool = True) -> QLabel:
    lab = QLabel(text, parent)
    if kind:
        lab.setObjectName(kind)
    lab.setWordWrap(wrap)
    return lab


def hline() -> QFrame:
    line = QFrame()
    line.setObjectName("line")
    return line


# ----------------------------------------------------------------- switch & segmented

class Toggle(QAbstractButton):
    """An on/off switch."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(48, 28)
        self._pos = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    def _animate(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, v: float) -> None:
        self._pos = v
        self.update()

    knob = Property(float, _get_knob, _set_knob)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(48, 28)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        off, on = QColor("#D9D1C7"), QColor(theme.VIOLET)
        t = self._pos
        track = QColor(
            round(off.red() + (on.red() - off.red()) * t),
            round(off.green() + (on.green() - off.green()) * t),
            round(off.blue() + (on.blue() - off.blue()) * t),
        )
        if not self.isEnabled():
            track.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(0, 0, 48, 28), 14, 14)
        p.setBrush(QColor("white"))
        p.drawEllipse(QPointF(14 + 20 * t, 14), 10, 10)
        if self.hasFocus():
            p.setPen(QPen(QColor(theme.VIOLET), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(1, 1, 46, 26), 13, 13)


class ToggleRow(QWidget):
    """A title, an optional hint below it, and a switch on the right."""

    toggled = Signal(bool)

    def __init__(self, title: str, hint: str = "", checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 6, 0, 6)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title = label(title)
        text.addWidget(self.title)
        if hint:
            text.addWidget(label(hint, "small"))
        row.addLayout(text, 1)
        self.switch = Toggle(checked)
        self.switch.setAccessibleName(title)
        self.switch.toggled.connect(self.toggled)
        row.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignVCenter)

    def isChecked(self) -> bool:  # noqa: N802 - Qt-style name
        return self.switch.isChecked()

    def setChecked(self, on: bool) -> None:  # noqa: N802
        self.switch.setChecked(on)


SEG_QSS = """
QFrame#segmented { background: %(BORDER)s; border-radius: 20px; }
QPushButton#seg { background: transparent; border-radius: 16px; min-height: 32px; padding: 0 12px; font-size: 14px; font-weight: 600; color: %(INK)s; }
QPushButton#seg:hover { color: %(VIOLET)s; }
QPushButton#seg:checked { background: white; color: %(VIOLET)s; }
"""


class Segmented(QFrame):
    """A few mutually exclusive choices in a pill (e.g. Tiny / Small / Medium / Large)."""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], current: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("segmented")
        self.setStyleSheet(SEG_QSS % {"BORDER": theme.BORDER, "INK": theme.INK, "VIOLET": theme.VIOLET})
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        for key, text in options:
            b = QPushButton(text)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self._group.addButton(b)
            self._buttons[key] = b
            row.addWidget(b)
        self.set_value(current if current in self._buttons else options[0][0])
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def value(self) -> str:
        for key, b in self._buttons.items():
            if b.isChecked():
                return key
        return ""

    def set_value(self, key: str | None) -> None:
        if key in self._buttons:
            self._buttons[key].setChecked(True)
        else:  # nothing chosen (e.g. pets with mixed sizes)
            self._group.setExclusive(False)
            for b in self._buttons.values():
                b.setChecked(False)
            self._group.setExclusive(True)

    def button(self, key: str) -> QPushButton:
        return self._buttons[key]


# ----------------------------------------------------------------- banner

class Banner(QFrame):
    """A soft message strip: kind "info" (violet) or "warn" (coral)."""

    action = Signal()

    def __init__(self, text: str = "", kind: str = "info", action_text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("banner")
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 12, 12, 12)
        row.setSpacing(12)
        self._icon = QLabel()
        self._icon.setFixedSize(22, 22)
        row.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        self.text = label(text)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.text, 1)
        self.button = QPushButton(action_text)
        self.button.setObjectName("small")
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self.action)
        self.button.setVisible(bool(action_text))
        row.addWidget(self.button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.set_kind(kind)

    def set_kind(self, kind: str) -> None:
        warn = kind == "warn"
        bg, accent = (theme.WARN_TINT, theme.CORAL) if warn else (theme.VIOLET_TINT, theme.VIOLET)
        self.setStyleSheet(
            f"QFrame#banner {{ background: {bg}; border-radius: 16px; }}"
            f"QPushButton#small {{ background: white; color: {accent}; border: 2px solid {accent}; }}"
        )
        self._icon.setPixmap(theme.icon_for("sparkle" if not warn else "search", accent, 22).pixmap(22, 22))

    def show_message(self, text: str, kind: str = "info", action_text: str = "") -> None:
        self.text.setText(text)
        self.set_kind(kind)
        self.button.setText(action_text)
        self.button.setVisible(bool(action_text))
        self.show()


# ----------------------------------------------------------------- checkerboard

_checker_cache: dict[int, QPixmap] = {}


def checker_brush(cell: int = 12) -> QBrush:
    pm = _checker_cache.get(cell)
    if pm is None:
        pm = QPixmap(cell * 2, cell * 2)
        pm.fill(QColor(theme.CHECK_A))
        p = QPainter(pm)
        p.fillRect(0, 0, cell, cell, QColor(theme.CHECK_B))
        p.fillRect(cell, cell, cell, cell, QColor(theme.CHECK_B))
        p.end()
        _checker_cache[cell] = pm
    return QBrush(pm)


def paint_checker(p: QPainter, rect: QRectF, radius: float = 20.0, cell: int = 12) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(checker_brush(cell))
    p.drawPath(path)
    p.restore()


# ----------------------------------------------------------------- drop zone

class DropZone(QFrame):
    """"Drop an image here, or click to choose". Also takes pasted pictures."""

    fileChosen = Signal(Path)
    imageChosen = Signal(QImage)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(420, 280)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Drop an image here, or click to choose")
        self._hover = False
        self._drag = False

    def choose(self) -> None:
        start = str(Path.home() / "Pictures") if (Path.home() / "Pictures").is_dir() else str(Path.home())
        name, _ = QFileDialog.getOpenFileName(self.window(), "Choose a picture", start, PICTURE_FILTER)
        if name:
            self.fileChosen.emit(Path(name))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.choose()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.choose()
        else:
            super().keyPressEvent(event)

    def enterEvent(self, _e) -> None:  # noqa: N802
        self._hover = True
        self.update()

    def leaveEvent(self, _e) -> None:  # noqa: N802
        self._hover = False
        self.update()

    @staticmethod
    def _usable(mime) -> bool:
        return mime.hasUrls() or mime.hasImage()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._usable(event.mimeData()):
            event.acceptProposedAction()
            self._drag = True
            self.update()

    def dragLeaveEvent(self, _e) -> None:  # noqa: N802
        self._drag = False
        self.update()

    def dropEvent(self, event) -> None:  # noqa: N802
        self._drag = False
        self.update()
        if not take_picture_from_mime(event.mimeData(), self.fileChosen.emit, self.imageChosen.emit):
            return
        event.acceptProposedAction()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        active = self._drag or self._hover
        p.setBrush(QColor(theme.VIOLET_TINT) if active else QColor(theme.SURFACE))
        pen = QPen(QColor(theme.VIOLET) if active else QColor("#D8CCBE"), 2.5, Qt.PenStyle.DashLine)
        pen.setDashPattern([4, 3])
        p.setPen(pen)
        p.drawRoundedRect(r, 24, 24)
        cx, cy = r.center().x(), r.center().y()
        # A picture card with a little plus badge.
        bubble = QRectF(cx - 40, cy - 78, 80, 80)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.VIOLET_TINT) if not active else QColor("white"))
        p.drawEllipse(bubble)
        theme.paint_icon(p, "image", bubble.adjusted(18, 18, -18, -18), theme.VIOLET)
        p.setPen(QColor(theme.INK))
        p.setFont(theme.font(18, QFont.Weight.DemiBold))
        p.drawText(QRectF(r.x(), cy + 16, r.width(), 30), Qt.AlignmentFlag.AlignCenter,
                   "Drop your picture here" if self._drag else "Drop an image here, or click to choose")
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.font(14))
        p.drawText(QRectF(r.x(), cy + 48, r.width(), 24), Qt.AlignmentFlag.AlignCenter,
                   "PNG, JPG, WEBP or GIF  ·  or paste with Ctrl+V")


def take_picture_from_mime(mime, on_file, on_image) -> bool:
    """Hand a dropped/pasted picture to one of the callbacks. False if there was none."""
    if mime.hasUrls():
        for url in mime.urls():
            if url.isLocalFile():
                on_file(Path(url.toLocalFile()))
                return True
    if mime.hasImage():
        img = mime.imageData()
        if isinstance(img, QPixmap):
            img = img.toImage()
        if isinstance(img, QImage) and not img.isNull():
            on_image(img)
            return True
    return False


# ----------------------------------------------------------------- live preview

class PetPreview(QWidget):
    """The cut-out on a checkerboard, gently breathing and watching the mouse."""

    SCALE = {"tiny": 0.38, "small": 0.52, "medium": 0.7, "large": 0.9}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._cutout: Image.Image | None = None
        self._size = "medium"
        self._pixel = False
        self._detail = "fine"
        self._faces_left = False
        self._sprite: PetSprite | None = None
        self._ctrl: PetController | None = None
        self._pose = Pose()
        self._dirty = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._rng = random.Random(4)

    def set_cutout(self, img: Image.Image | None) -> None:
        self._cutout = img
        self._ctrl = None  # a different picture is a different pet
        self._dirty = True
        self.update()

    def set_size(self, key: str) -> None:
        self._size = key if key in self.SCALE else "medium"
        self._dirty = True
        self.update()

    def set_pixel_art(self, on: bool, detail: str = "fine") -> None:
        self._pixel, self._detail = bool(on), detail
        self._dirty = True
        self.update()

    def set_faces_left(self, on: bool) -> None:
        self._faces_left = bool(on)
        self._dirty = True
        self.update()

    def showEvent(self, e) -> None:  # noqa: N802
        self._timer.start(33)
        super().showEvent(e)

    def hideEvent(self, e) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(e)

    def resizeEvent(self, e) -> None:  # noqa: N802
        self._dirty = True
        super().resizeEvent(e)

    def _floor(self) -> float:
        return self.height() - 34.0

    def _rebuild(self) -> None:
        self._dirty = False
        self._sprite = None
        if self._cutout is None or self.width() < 20 or self.height() < 40:
            return
        try:
            target = max(24, int((self.height() - 60) * self.SCALE[self._size]))
            grid = pixel_rows(self._size, self._detail)  # the same art pixels as on the desktop, shown bigger
            self._sprite = PetSprite(self._cutout, target, self._pixel, grid, self.devicePixelRatioF(), self._faces_left)
            # Keep it inside the box even for very wide characters.
            if self._sprite.width > self.width() - 40:
                target = max(24, int(target * (self.width() - 40) / self._sprite.width))
                self._sprite = PetSprite(self._cutout, target, self._pixel, grid, self.devicePixelRatioF(), self._faces_left)
        except Exception:  # noqa: BLE001 - a preview problem must never break the wizard
            log.exception("preview could not draw this picture")
            self._sprite = None
            return
        foot = (self.width() / 2.0, self._floor())
        if self._ctrl is not None:  # same pet, new size/look: no fresh turn-around
            self._ctrl.resize(self._sprite.width, self._sprite.height)
            self._ctrl.foot = foot
            return
        self._ctrl = PetController(self._sprite.width, self._sprite.height, personality.get("calm"),
                                   foot=foot, rng=self._rng, quiet=True)
        self._ctrl.facing = -1 if self.mapFromGlobal(QCursor.pos()).x() < foot[0] else 1

    def _tick(self) -> None:
        if self._dirty:
            self._rebuild()
        if self._ctrl is None or self._sprite is None:
            return
        cursor = self.mapFromGlobal(QCursor.pos())
        world = World(self._floor(), 20.0, self.width() - 20.0, (float(cursor.x()), float(cursor.y())))
        res = self._ctrl.tick(time.monotonic(), world)
        self._ctrl.foot = (self.width() / 2.0, self._floor())  # stays put in the preview
        self._pose = res.pose
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        if self._dirty:
            self._rebuild()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_checker(p, QRectF(self.rect()), 22)
        if self._sprite is None:
            return
        cx, floor = self.width() / 2.0, self._floor()
        shadow_w = self._sprite.width * 0.42 * (self._pose.sx if self._pose.sx > 0 else 1.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(45, 42, 50, 28))
        p.drawEllipse(QPointF(cx, floor + 2), max(8.0, shadow_w), 6)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._pixel)
        self._sprite.paint(p, QPointF(cx, floor), self._pose)


# ----------------------------------------------------------------- spinner

class Spinner(QWidget):
    """Three soft dots hopping in turn."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(120, 60)
        self._t0 = time.monotonic()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)

    def showEvent(self, e) -> None:  # noqa: N802
        self._timer.start(30)
        super().showEvent(e)

    def hideEvent(self, e) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = time.monotonic() - self._t0
        colors = (theme.VIOLET, theme.CORAL, theme.SUCCESS)
        for i, c in enumerate(colors):
            phase = (t * 1.6 - i * 0.18) % 1.0
            lift = math.sin(phase * math.pi) ** 2 if phase < 0.5 else 0.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(c))
            x = 30 + i * 30
            p.drawEllipse(QPointF(x, 42 - 22 * lift), 9, 9 - 2 * (1 - lift) * 0.5)


# ----------------------------------------------------------------- dialogs

class _Dialog(QDialog):
    def __init__(self, parent: QWidget | None, title: str, text: str, ok: str, cancel: str | None, danger: bool) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(420)
        col = QVBoxLayout(self)
        col.setContentsMargins(28, 24, 28, 24)
        col.setSpacing(12)
        col.addWidget(label(title, "section"))
        col.addWidget(label(text, "muted"))
        col.addSpacing(8)
        row = QHBoxLayout()
        row.addStretch(1)
        if cancel:
            c = SecondaryButton(cancel)
            c.clicked.connect(self.reject)
            row.addWidget(c)
        b = DangerButton(ok) if danger else PrimaryButton(ok)
        b.setDefault(True)
        b.clicked.connect(self.accept)
        row.addWidget(b)
        col.addLayout(row)


def confirm(parent: QWidget | None, title: str, text: str, ok: str = "OK", cancel: str = "Cancel", danger: bool = False) -> bool:
    return _Dialog(parent, title, text, ok, cancel, danger).exec() == QDialog.DialogCode.Accepted


def inform(parent: QWidget | None, title: str, text: str, ok: str = "OK") -> None:
    _Dialog(parent, title, text, ok, None, False).exec()


def friendly_load_error(exc: BaseException) -> str:
    """The message to show for a picture that couldn't be used. Never a traceback."""
    from appinfo import FriendlyError

    if isinstance(exc, FriendlyError):
        return exc.message
    return "That picture didn't work for me. Could you try a different one?"


def picture_dialog_dir() -> str:
    pics = Path.home() / "Pictures"
    return str(pics if pics.is_dir() else Path.home())

