"""Hearts, sparkles, z's and the speech bubble, drawn in a separate window that
ignores the mouse completely (WindowTransparentForInput = WS_EX_TRANSPARENT),
so effects never block a click on whatever is behind them."""
from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from engine.particles import ParticleSystem

INK = QColor("#2D2A32")
BORDER = QColor("#ECE4DA")
VIOLET = QColor("#7C5CFF")
HEART = QColor("#FF6F91")
GOLD = QColor("#FFC93C")
DUST = QColor("#BDB3A8")
GRID = 16  # the window snaps to this grid so it doesn't resize every frame


class EffectsOverlay(QWidget):
    def __init__(self, always_on_top: bool = True, rng: random.Random | None = None) -> None:
        super().__init__(None)
        self.setWindowFlags(_flags(always_on_top))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.particles = ParticleSystem()
        self.rng = rng or random.Random()
        self._bubble: str | None = None
        self._bubble_t = 0.0
        self._bubble_len = 0.0
        self._bubble_at = QPointF()
        self._font = QFont("Segoe UI Variable Text")
        self._font.setPixelSize(14)
        self._letter = QFont("Segoe UI Variable Display")
        self._letter.setWeight(QFont.Weight.DemiBold)

    def set_always_on_top(self, on: bool) -> None:
        visible = self.isVisible()
        self.setWindowFlags(_flags(on))
        if visible:
            self.show()

    def emit_effect(self, kind: str, origin: tuple[float, float], count: int, size: float) -> None:
        self.particles.emit(kind, origin, count, self.rng, size=size)

    def say(self, text: str, head_top: tuple[float, float]) -> None:
        text = " ".join(str(text).split())[:120]
        if not text:
            return
        self._bubble = text
        self._bubble_t = 0.0
        self._bubble_len = min(7.0, 2.5 + 0.06 * len(text))
        self._bubble_at = QPointF(*head_top)

    def follow(self, head_top: tuple[float, float]) -> None:
        """Keep the bubble above the pet's head while it moves."""
        self._bubble_at = QPointF(*head_top)

    @property
    def active(self) -> bool:
        return self.particles.active or self._bubble is not None

    @property
    def needs_smooth(self) -> bool:
        return self.particles.needs_smooth or (self._bubble is not None and self._bubble_alpha() < 1.0)

    def step(self, dt: float) -> bool:
        """Advance the effects; place, show or hide the window. True while anything shows."""
        self.particles.update(dt)
        if self._bubble is not None:
            self._bubble_t += dt
            if self._bubble_t >= self._bubble_len:
                self._bubble = None
        if not self.active:
            if self.isVisible():
                self.hide()
            return False
        rect = self._content_rect()
        left = math.floor(rect.left() / GRID) * GRID
        top = math.floor(rect.top() / GRID) * GRID
        right = math.ceil(rect.right() / GRID) * GRID
        bottom = math.ceil(rect.bottom() / GRID) * GRID
        geo = QRect(int(left), int(top), int(right - left), int(bottom - top))
        if geo != self.geometry():
            self.setGeometry(geo)
        if not self.isVisible():
            self.show()
            self.raise_()
        self.update()
        return True

    def clear(self) -> None:
        self.particles.clear()
        self._bubble = None
        self.hide()

    # ------------------------------------------------------------------ drawing

    def _bubble_alpha(self) -> float:
        t, end = self._bubble_t, self._bubble_len
        return max(0.0, min(1.0, t / 0.2, (end - t) / 0.4))

    def _bubble_rect(self) -> QRectF:
        assert self._bubble is not None
        fm = QFontMetricsF(self._font)
        text = fm.boundingRect(QRectF(0, 0, 200, 400), int(Qt.TextFlag.TextWordWrap), self._bubble)
        w, h = text.width() + 24.0, text.height() + 14.0
        tip = self._bubble_at
        return QRectF(tip.x() - w / 2.0, tip.y() - h - 12.0, w, h)

    def _content_rect(self) -> QRectF:
        rect = QRectF()
        for p in self.particles.particles:
            r = p.size * 1.6 + 6.0
            rect = rect.united(QRectF(p.x - r, p.y - r, 2 * r, 2 * r))
        if self._bubble is not None:
            rect = rect.united(self._bubble_rect().adjusted(-4, -4, 4, 16))
        return rect

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        origin = QPointF(self.geometry().topLeft())
        for p in self.particles.particles:
            if p.alpha <= 0.01 or p.scale <= 0.01:
                continue
            painter.save()
            painter.setOpacity(p.alpha)
            painter.translate(p.x - origin.x(), p.y - origin.y())
            painter.rotate(p.rot)
            painter.scale(p.scale, p.scale)
            _draw_particle(painter, p.kind, p.size, self._letter)
            painter.restore()
        if self._bubble is not None:
            painter.setOpacity(self._bubble_alpha())
            self._draw_bubble(painter, origin)
        painter.end()

    def _draw_bubble(self, painter: QPainter, origin: QPointF) -> None:
        rect = self._bubble_rect().translated(-origin)
        tip = self._bubble_at - origin
        path = QPainterPath()
        path.addRoundedRect(rect, 12.0, 12.0)
        tail = QPainterPath()
        tail.moveTo(tip.x() - 7.0, rect.bottom() - 1.0)
        tail.lineTo(tip.x(), rect.bottom() + 9.0)
        tail.lineTo(tip.x() + 7.0, rect.bottom() - 1.0)
        tail.closeSubpath()
        path = path.united(tail)
        painter.setPen(QPen(BORDER, 1.5))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawPath(path)
        painter.setPen(INK)
        painter.setFont(self._font)
        painter.drawText(rect.adjusted(12, 7, -12, -7), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), self._bubble or "")


def _flags(always_on_top: bool) -> Qt.WindowType:
    flags = (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.Tool
        | Qt.WindowType.WindowTransparentForInput
        | Qt.WindowType.WindowDoesNotAcceptFocus
        | Qt.WindowType.NoDropShadowWindowHint
    )
    if always_on_top:
        flags |= Qt.WindowType.WindowStaysOnTopHint
    return flags


def _heart_path(s: float) -> QPainterPath:
    path = QPainterPath()
    path.moveTo(0.0, s * 0.35)
    path.cubicTo(-s * 0.9, -s * 0.2, -s * 0.45, -s * 0.85, 0.0, -s * 0.38)
    path.cubicTo(s * 0.45, -s * 0.85, s * 0.9, -s * 0.2, 0.0, s * 0.35)
    return path


def _star_path(s: float) -> QPainterPath:
    path = QPainterPath()
    path.moveTo(0.0, -s)
    path.quadTo(0.0, 0.0, s, 0.0)
    path.quadTo(0.0, 0.0, 0.0, s)
    path.quadTo(0.0, 0.0, -s, 0.0)
    path.quadTo(0.0, 0.0, 0.0, -s)
    return path


def _note_path(s: float) -> QPainterPath:
    path = QPainterPath()
    path.addEllipse(QRectF(-s * 0.42, s * 0.12, s * 0.5, s * 0.36))
    path.addRect(QRectF(s * 0.02, -s * 0.55, s * 0.1, s * 0.85))
    flag = QPainterPath()
    flag.moveTo(s * 0.12, -s * 0.55)
    flag.cubicTo(s * 0.45, -s * 0.4, s * 0.5, -s * 0.2, s * 0.32, -s * 0.05)
    flag.cubicTo(s * 0.38, -s * 0.25, s * 0.25, -s * 0.33, s * 0.12, -s * 0.36)
    flag.closeSubpath()
    return path.united(flag)


def _draw_particle(painter: QPainter, kind: str, size: float, letter_font: QFont) -> None:
    if kind == "heart":
        painter.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
        painter.setBrush(HEART)
        painter.drawPath(_heart_path(size))
    elif kind == "sparkle":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(GOLD)
        painter.drawPath(_star_path(size * 0.6))
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawPath(_star_path(size * 0.25))
    elif kind in ("z", "question"):
        font = QFont(letter_font)
        font.setPixelSize(max(6, int(size)))
        path = QPainterPath()
        text = "z" if kind == "z" else "?"
        fm = QFontMetricsF(font)
        path.addText(QPointF(-fm.horizontalAdvance(text) / 2.0, fm.ascent() / 2.5), font, text)
        painter.setPen(QPen(QColor(255, 255, 255, 235), 3.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(VIOLET)
        painter.drawPath(path)
    elif kind == "dust":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(DUST)
        painter.drawEllipse(QPointF(0.0, 0.0), size * 0.5, size * 0.4)
    elif kind == "note":
        painter.setPen(QPen(QColor(255, 255, 255, 230), 1.5))
        painter.setBrush(VIOLET)
        painter.drawPath(_note_path(size))
