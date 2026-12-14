"""Look and feel: palette, fonts, the style sheet, and small painted icons.

Icons are QPainter paths on a 24-unit grid, so they stay crisp at any scale
and need no image files (and no emoji).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from storage import paths

log = logging.getLogger(__name__)

CREAM = "#FFF9F2"
SURFACE = "#FFFFFF"
INK = "#2D2A32"
MUTED = "#7A7380"
VIOLET = "#7C5CFF"
VIOLET_HOVER = "#6A4BEB"
VIOLET_TINT = "#F1ECFF"
CORAL = "#FF8A65"
SUCCESS = "#2EB67D"
BORDER = "#ECE4DA"
CHECK_A = "#FFFFFF"
CHECK_B = "#EFE9E2"
WARN_TINT = "#FFF1E8"

_family = "Segoe UI"


def font_family() -> str:
    return _family


def font(px: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont(_family)
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


QSS = """
QWidget { color: %(INK)s; font-family: "%(FONT)s"; font-size: 15px; }
QMainWindow, QDialog, #window { background: %(CREAM)s; }
QLabel#title { font-size: 26px; font-weight: 600; }
QLabel#subtitle, QLabel#muted { color: %(MUTED)s; }
QLabel#section { font-size: 17px; font-weight: 600; }
QLabel#small { color: %(MUTED)s; font-size: 13px; }
QPushButton { border: none; border-radius: 24px; min-height: 48px; padding: 0 28px; font-size: 16px; font-weight: 600; }
QPushButton#primary { background: %(VIOLET)s; color: white; }
QPushButton#primary:hover { background: %(VIOLET_HOVER)s; }
QPushButton#primary:disabled { background: #C9BEFF; }
QPushButton#secondary { background: %(SURFACE)s; color: %(INK)s; border: 2px solid %(BORDER)s; }
QPushButton#secondary:hover { border-color: %(VIOLET)s; color: %(VIOLET)s; }
QPushButton#danger { background: #E5484D; color: white; }
QPushButton#danger:hover { background: #CE3B40; }
QPushButton#link { background: transparent; color: %(VIOLET)s; min-height: 36px; padding: 0 8px; font-size: 15px; }
QPushButton#link:hover { color: %(VIOLET_HOVER)s; text-decoration: underline; }
QPushButton#small { min-height: 36px; border-radius: 18px; padding: 0 18px; font-size: 14px; }
QToolButton { border: none; border-radius: 18px; padding: 6px; background: transparent; }
QToolButton:hover { background: %(VIOLET_TINT)s; }
QLineEdit, QPlainTextEdit { background: %(SURFACE)s; border: 2px solid %(BORDER)s; border-radius: 14px; padding: 10px 14px; selection-background-color: %(VIOLET)s; }
QLineEdit:focus, QPlainTextEdit:focus { border-color: %(VIOLET)s; }
QLineEdit { min-height: 24px; font-size: 17px; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { width: 10px; background: transparent; margin: 4px; }
QScrollBar::handle:vertical { background: %(BORDER)s; border-radius: 4px; min-height: 40px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QMenu { background: %(SURFACE)s; border: 1px solid %(BORDER)s; border-radius: 12px; padding: 6px; }
QMenu::item { padding: 8px 22px 8px 14px; border-radius: 8px; }
QMenu::item:selected { background: %(VIOLET_TINT)s; color: %(INK)s; }
QMenu::item:disabled { color: %(MUTED)s; }
QMenu::separator { height: 1px; background: %(BORDER)s; margin: 6px 8px; }
QToolTip { background: %(INK)s; color: white; border: none; border-radius: 8px; padding: 6px 10px; }
QSlider::groove:horizontal { height: 6px; background: %(BORDER)s; border-radius: 3px; }
QSlider::sub-page:horizontal { background: %(VIOLET)s; border-radius: 3px; }
QSlider::handle:horizontal { width: 20px; height: 20px; margin: -7px 0; border-radius: 10px; background: white; border: 2px solid %(VIOLET)s; }
QFrame#card { background: %(SURFACE)s; border: 1px solid %(BORDER)s; border-radius: 20px; }
QFrame#line { background: %(BORDER)s; max-height: 1px; min-height: 1px; border: none; }
QMessageBox { background: %(CREAM)s; }
QMessageBox QPushButton { min-width: 110px; }
"""


def style_sheet() -> str:
    names = dict(INK=INK, CREAM=CREAM, MUTED=MUTED, VIOLET=VIOLET, VIOLET_HOVER=VIOLET_HOVER,
                 VIOLET_TINT=VIOLET_TINT, SURFACE=SURFACE, BORDER=BORDER, FONT=_family)
    return QSS % names


def apply_theme(app: QApplication) -> None:
    global _family
    try:
        families = set(QFontDatabase.families())
        for name in ("Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI"):
            if name in families:
                _family = name
                break
    except Exception:  # noqa: BLE001 - a missing font just means Qt's default
        log.debug("font lookup failed", exc_info=True)
    app.setFont(font(15))
    app.setStyle("Fusion")  # the same look on every Windows version; QSS does the rest
    app.setStyleSheet(style_sheet())
    app.setWindowIcon(app_icon())


def app_icon() -> QIcon:
    icon = QIcon()
    for name in ("petmaker.ico", "petmaker.png"):
        p = paths.resource("icons", name)
        if p.is_file():
            icon = QIcon(str(p))
            if not icon.isNull():
                return icon
    return icon_for("paw", VIOLET, 64)


# ----------------------------------------------------------------- icons

def _stroke(p: QPainter, color: QColor, width: float = 2.0) -> None:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _plus(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.4)
    p.drawLine(QPointF(12, 5), QPointF(12, 19))
    p.drawLine(QPointF(5, 12), QPointF(19, 12))


def _image(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawRoundedRect(QRectF(3, 5, 18, 14), 3, 3)
    p.drawEllipse(QPointF(9, 10), 1.8, 1.8)
    path = QPainterPath(QPointF(4, 18))
    path.lineTo(10, 13)
    path.lineTo(14, 16)
    path.lineTo(17, 13.5)
    path.lineTo(20.5, 17)
    p.drawPath(path)


def _heart(p: QPainter, c: QColor) -> None:
    path = QPainterPath(QPointF(12, 20))
    path.cubicTo(4, 14.5, 2.5, 10, 4.5, 7)
    path.cubicTo(6.5, 4, 10.5, 4.5, 12, 7.5)
    path.cubicTo(13.5, 4.5, 17.5, 4, 19.5, 7)
    path.cubicTo(21.5, 10, 20, 14.5, 12, 20)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    p.drawPath(path)


def _gear(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.0)
    p.drawEllipse(QPointF(12, 12), 3, 3)
    path = QPainterPath()
    for i in range(16):
        a = i * math.pi / 8
        r = 8.6 if i % 2 == 0 else 6.6
        pt = QPointF(12 + r * math.cos(a), 12 + r * math.sin(a))
        if i == 0:
            path.moveTo(pt)
        else:
            path.lineTo(pt)
    path.closeSubpath()
    p.drawPath(path)


def _trash(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(4.5, 7), QPointF(19.5, 7))
    p.drawLine(QPointF(9.5, 7), QPointF(10, 4.5))
    p.drawLine(QPointF(10, 4.5), QPointF(14, 4.5))
    p.drawLine(QPointF(14, 4.5), QPointF(14.5, 7))
    path = QPainterPath(QPointF(6.5, 7))
    path.lineTo(7.5, 19.5)
    path.lineTo(16.5, 19.5)
    path.lineTo(17.5, 7)
    p.drawPath(path)


def _eye(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath(QPointF(2.5, 12))
    path.quadTo(12, 2, 21.5, 12)
    path.quadTo(12, 22, 2.5, 12)
    p.drawPath(path)
    p.setBrush(c)
    p.drawEllipse(QPointF(12, 12), 2.6, 2.6)


def _eye_off(p: QPainter, c: QColor) -> None:
    _eye(p, c)
    _stroke(p, c)
    p.drawLine(QPointF(4, 20), QPointF(20, 4))


def _brush(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(20, 4), QPointF(11, 13))
    p.setBrush(c)
    path = QPainterPath(QPointF(10, 12))
    path.cubicTo(6, 12, 6.5, 16, 4, 19.5)
    path.cubicTo(8.5, 20, 12.5, 18, 12, 14)
    path.closeSubpath()
    p.drawPath(path)


def _eraser(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath(QPointF(9, 19.5))
    path.lineTo(4.5, 15)
    path.lineTo(14, 5.5)
    path.lineTo(20, 11.5)
    path.lineTo(12, 19.5)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(9.5, 10), QPointF(15.5, 16))
    p.drawLine(QPointF(9, 19.5), QPointF(20, 19.5))


def _undo(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath(QPointF(8, 9))
    path.lineTo(18, 9)
    path.cubicTo(22, 9, 22, 18, 18, 18)
    path.lineTo(11, 18)
    p.drawPath(path)
    p.drawLine(QPointF(8, 9), QPointF(11.5, 5.5))
    p.drawLine(QPointF(8, 9), QPointF(11.5, 12.5))


def _back(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.4)
    p.drawLine(QPointF(19, 12), QPointF(5, 12))
    p.drawLine(QPointF(5, 12), QPointF(11, 6))
    p.drawLine(QPointF(5, 12), QPointF(11, 18))


def _check(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.6)
    p.drawLine(QPointF(5, 12.5), QPointF(10, 17.5))
    p.drawLine(QPointF(10, 17.5), QPointF(19, 7))


def _more(p: QPainter, c: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    for x in (6, 12, 18):
        p.drawEllipse(QPointF(x, 12), 1.9, 1.9)


def _sparkle(p: QPainter, c: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    for cx, cy, r in ((10, 13, 7.5), (18.5, 5.5, 3.5)):
        path = QPainterPath(QPointF(cx, cy - r))
        path.quadTo(cx, cy, cx + r, cy)
        path.quadTo(cx, cy, cx, cy + r)
        path.quadTo(cx, cy, cx - r, cy)
        path.quadTo(cx, cy, cx, cy - r)
        p.drawPath(path)


def _moon(p: QPainter, c: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    outer = QPainterPath()
    outer.addEllipse(QPointF(12, 12), 8.5, 8.5)
    cut = QPainterPath()
    cut.addEllipse(QPointF(16.5, 8.5), 7, 7)
    p.drawPath(outer.subtracted(cut))


def _leaf(p: QPainter, c: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    path = QPainterPath(QPointF(5, 19))
    path.cubicTo(3, 9, 10, 4, 20, 4)
    path.cubicTo(20, 14, 15, 20, 5, 19)
    p.drawPath(path)
    _stroke(p, QColor(255, 255, 255, 200), 1.6)
    p.drawLine(QPointF(6, 18), QPointF(15, 9))


def _search(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.2)
    p.drawEllipse(QPointF(10.5, 10.5), 6, 6)
    p.drawLine(QPointF(15, 15), QPointF(20, 20))


def _paw(p: QPainter, c: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    p.drawEllipse(QPointF(12, 15.5), 5, 4.2)
    for x, y in ((6, 10), (9.5, 6), (14.5, 6), (18, 10)):
        p.drawEllipse(QPointF(x, y), 2.1, 2.5)


def _export(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(12, 15), QPointF(12, 3.5))
    p.drawLine(QPointF(12, 3.5), QPointF(8, 7.5))
    p.drawLine(QPointF(12, 3.5), QPointF(16, 7.5))
    path = QPainterPath(QPointF(5, 12))
    path.lineTo(5, 20)
    path.lineTo(19, 20)
    path.lineTo(19, 12)
    p.drawPath(path)


def _import(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(12, 3.5), QPointF(12, 15))
    p.drawLine(QPointF(12, 15), QPointF(8, 11))
    p.drawLine(QPointF(12, 15), QPointF(16, 11))
    path = QPainterPath(QPointF(5, 12))
    path.lineTo(5, 20)
    path.lineTo(19, 20)
    path.lineTo(19, 12)
    p.drawPath(path)


def _pencil(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath(QPointF(4.5, 19.5))
    path.lineTo(5.5, 15)
    path.lineTo(16, 4.5)
    path.lineTo(19.5, 8)
    path.lineTo(9, 18.5)
    path.closeSubpath()
    p.drawPath(path)


def _flip(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(12, 3), QPointF(12, 21))
    for sx in (-1, 1):
        path = QPainterPath(QPointF(12 + sx * 2.5, 6))
        path.lineTo(12 + sx * 9, 18)
        path.lineTo(12 + sx * 2.5, 18)
        path.closeSubpath()
        p.drawPath(path)


_PAINTERS: dict[str, Callable[[QPainter, QColor], None]] = {
    "plus": _plus, "image": _image, "heart": _heart, "gear": _gear, "trash": _trash, "eye": _eye,
    "eye-off": _eye_off, "brush": _brush, "eraser": _eraser, "undo": _undo, "back": _back, "check": _check,
    "more": _more, "sparkle": _sparkle, "moon": _moon, "leaf": _leaf, "search": _search, "paw": _paw,
    "export": _export, "import": _import, "pencil": _pencil, "flip": _flip,
}
ICON_NAMES = tuple(_PAINTERS)


def paint_icon(painter: QPainter, name: str, rect: QRectF, color: str | QColor) -> None:
    fn = _PAINTERS.get(name)
    if fn is None:
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.x(), rect.y())
    painter.scale(rect.width() / 24.0, rect.height() / 24.0)
    fn(painter, QColor(color))
    painter.restore()


def icon_for(name: str, color: str | QColor = INK, size: int = 24) -> QIcon:
    icon = QIcon()
    for scale in (1, 2):
        pm = QPixmap(size * scale, size * scale)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        paint_icon(p, name, QRectF(0, 0, size * scale, size * scale), color)
        p.end()
        pm.setDevicePixelRatio(scale)
        icon.addPixmap(pm)
    return icon
