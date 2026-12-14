"""One desktop pet: a frameless, see-through, always-on-top window.

Click-through without a mask: a translucent Qt window on Windows is a layered
window, and Windows hit-tests layered windows per pixel. Pixels with alpha 0
let the mouse through to whatever is behind; any alpha >= 1 catches it. So the
window draws nothing but the character (effects live in an input-transparent
overlay) and the renderer clears faint edge alpha.
"""
from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QPainter, QScreen
from PySide6.QtWidgets import QApplication, QWidget

from engine import winapi
from engine.controller import PetController
from engine.overlay import EffectsOverlay
from engine.personality import Personality
from engine.pose import Pose, S, TickResult, World
from engine.renderer import PetSprite
from storage import paths

log = logging.getLogger(__name__)

FAST_MS = 33  # ~30 FPS while moving
SLOW_MS = 200  # ~5 FPS while just breathing
SHRINK_AFTER = 1.5  # seconds a big window waits before shrinking back


@dataclass
class PetLook:
    name: str
    height_px: int  # on-screen character height, logical px
    pixel_art: bool = False
    pixel_grid: int = 32
    faces_left: bool = False  # the picture itself looks left


@dataclass
class EngineOptions:
    always_on_top: bool = True
    quiet_mode: bool = False
    sounds: bool = False
    speech_bubbles: bool = False
    bubble_lines: list[str] = field(default_factory=list)


class PetWindow(QWidget):
    settled = Signal(str, dict)  # pet_id, {"x", "y", "screen"}: feet, global logical px
    menuRequested = Signal(str, QPoint)  # pet_id, global position

    def __init__(
        self,
        pet_id: str,
        cutout: Image.Image,
        look: PetLook,
        personality: Personality,
        options: EngineOptions,
        *,
        position: dict | None = None,
        clock: Callable[[], float] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(None)
        self.pet_id = pet_id
        self._cutout = cutout
        self._look = look
        self._options = options
        self._clock = clock or time.monotonic
        self._rng = rng or random.Random()
        self.setWindowFlags(_flags(options.always_on_top))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setWindowTitle(look.name)
        self.setAccessibleName(look.name)

        foot = _initial_foot(position)
        screen = _screen_for(*foot) if foot else QGuiApplication.primaryScreen()
        self._sprite = self._make_sprite(screen.devicePixelRatio() if screen else 1.0)
        if foot is None:
            foot = _default_foot(self._sprite.width)
        elif screen is not None and QGuiApplication.screenAt(QPoint(int(foot[0]), int(foot[1]) - 2)) is None:
            # Its spot is on no screen any more (a monitor was unplugged or
            # rearranged): stand on the nearest screen's floor instead.
            g = screen.availableGeometry()
            side = max(self._sprite.foot[0], self._sprite.width - self._sprite.foot[0]) + 1.0
            x = min(max(foot[0], g.x() + side), g.x() + g.width() - side)
            foot = (x, float(g.y() + g.height()))
        self._ctrl = PetController(
            self._sprite.width, self._sprite.height, personality, foot=foot, rng=self._rng, quiet=options.quiet_mode
        )
        self._overlay = EffectsOverlay(options.always_on_top, self._rng)
        self._pose = Pose()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.tick_once)
        self._last_t: float | None = None
        self._box = (0, 0, 0, 0)  # window rect relative to the feet: left, top, right, bottom
        self._frac = (0.0, 0.0)
        self._shrink_at: float | None = None
        self._press: QPointF | None = None
        self._dragging = False
        self._suppress_click = False
        self._running = False
        self._paused = False
        self._place(self._ctrl.foot, self._pose, 0.0)

    # ------------------------------------------------------------------ public

    @property
    def controller(self) -> PetController:
        return self._ctrl

    @property
    def sprite(self) -> PetSprite:
        return self._sprite

    @property
    def overlay(self) -> EffectsOverlay:
        return self._overlay

    def start(self, drop_in: bool = True) -> None:
        self._running = True
        self._paused = False
        now = self._clock()
        if drop_in:
            self._ctrl.drop_in(self._world(), now)
        self._last_t = None
        self.tick_once()
        self.show()
        self._timer.start(FAST_MS)

    def stop(self) -> None:
        self._running = False
        self._timer.stop()
        self._overlay.clear()
        self.hide()

    def dispose(self) -> None:
        """Close for good (the pet was deleted or the app is quitting)."""
        self.stop()
        self._overlay.close()
        self._overlay.deleteLater()
        self.close()
        self.deleteLater()

    def set_paused(self, paused: bool) -> None:
        if paused == self._paused:
            return
        self._paused = paused
        if paused:
            self._timer.stop()
            self._overlay.clear()
            self.hide()
        elif self._running:
            self._last_t = None
            self.tick_once()
            self.show()
            self._timer.start(FAST_MS)

    @property
    def paused(self) -> bool:
        return self._paused

    def set_look(self, look: PetLook, cutout: Image.Image | None = None) -> None:
        self._look = look
        if cutout is not None:
            self._cutout = cutout
        self._sprite = self._make_sprite(self._sprite.dpr)
        self._ctrl.resize(self._sprite.width, self._sprite.height)
        self.setWindowTitle(look.name)
        self.setAccessibleName(look.name)
        self._box = (0, 0, 0, 0)
        self._place(self._ctrl.foot, self._pose, self._clock())
        self.update()

    def set_personality(self, p: Personality) -> None:
        self._ctrl.set_personality(p)

    def set_options(self, options: EngineOptions) -> None:
        old = self._options
        self._options = options
        self._ctrl.set_quiet(options.quiet_mode)
        if options.always_on_top != old.always_on_top:
            visible = self.isVisible()
            self.setWindowFlags(_flags(options.always_on_top))
            self._overlay.set_always_on_top(options.always_on_top)
            if visible:
                self.show()

    def sleep_now(self) -> None:
        self._ctrl.sleep_now(self._clock())
        self._kick()

    def wake(self) -> None:
        self._ctrl.wake(self._clock())
        self._kick()

    def feet_position(self) -> dict:
        x, y = self._ctrl.foot
        screen = _screen_for(x, y)
        return {"x": round(x, 1), "y": round(y, 1), "screen": screen.name() if screen else ""}

    def tick_once(self) -> None:
        """Advance one frame (the timer calls this; tests call it with a fake clock)."""
        now = self._clock()
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 0.1)
        self._last_t = now
        if abs(self.devicePixelRatioF() - self._sprite.dpr) > 0.01 and self.isVisible():
            # Moved to a monitor with a different scale: redraw the picture for it.
            self._sprite = self._make_sprite(self.devicePixelRatioF())
            self._ctrl.resize(self._sprite.width, self._sprite.height)
            self._box = (0, 0, 0, 0)
        result = self._ctrl.tick(now, self._world())
        self._pose = result.pose
        self._react(result)
        self._place(result.foot, result.pose, now)
        self.update()
        effects = self._overlay.step(dt)
        if self._timer.isActive():
            fast = result.fast or self._dragging or (effects and self._overlay.needs_smooth)
            interval = FAST_MS if fast else SLOW_MS
            if self._timer.interval() != interval:
                self._timer.setInterval(interval)

    # ------------------------------------------------------------------ frame

    def _make_sprite(self, dpr: float) -> PetSprite:
        look = self._look
        return PetSprite(self._cutout, look.height_px, look.pixel_art, look.pixel_grid, dpr, look.faces_left)

    def _world(self) -> World:
        x, y = self._ctrl.foot
        screen = _screen_for(x, y)
        cursor = QCursor.pos()
        if screen is None:
            return World(y, x, x, (float(cursor.x()), float(cursor.y())))
        g = screen.availableGeometry()
        side = max(self._sprite.foot[0], self._sprite.width - self._sprite.foot[0])
        return World(
            floor_y=float(g.y() + g.height()),
            min_x=float(g.x()) + side + 1.0,
            max_x=float(g.x() + g.width()) - side - 1.0,
            cursor=(float(cursor.x()), float(cursor.y())),
        )

    def _base_box(self) -> tuple[int, int, int, int]:
        """The resting window: just room for breathing, sitting and a sleepy tilt.

        Every frame Windows copies the whole window, so the resting size is
        kept tight; jumps and swings grow the window for a moment (see _place).
        """
        s = self._sprite
        side = max(s.foot[0], s.width - s.foot[0]) + 0.12 * s.height + 6.0
        return (-math.ceil(side), -math.ceil(s.height * 1.06 + 8.0), math.ceil(side), 6)

    def _place(self, foot: tuple[float, float], pose: Pose, now: float) -> None:
        """Size the window to fit this pose and put the feet where they belong."""
        l, t, r, b = self._sprite.bounds(pose)
        need = (math.floor(l) - 4, math.floor(t) - 4, math.ceil(r) + 4, math.ceil(b) + 4)
        box = self._box
        fits = box[0] <= need[0] and box[1] <= need[1] and box[2] >= need[2] and box[3] >= need[3]
        base = self._base_box()
        if not fits:
            grow = 0.2
            w, h = need[2] - need[0], need[3] - need[1]
            box = (
                min(base[0], need[0] - int(w * grow)),
                min(base[1], need[1] - int(h * grow)),
                max(base[2], need[2] + int(w * grow)),
                max(base[3], need[3] + int(h * grow)),
            )
            self._shrink_at = None
        elif box != base:
            base_fits = base[0] <= need[0] and base[1] <= need[1] and base[2] >= need[2] and base[3] >= need[3]
            if not base_fits:
                self._shrink_at = None
            elif self._shrink_at is None:
                self._shrink_at = now + SHRINK_AFTER
            elif now >= self._shrink_at:
                box = base
                self._shrink_at = None
        self._box = box
        fx, fy = round(foot[0]), round(foot[1])
        self._frac = (foot[0] - fx, foot[1] - fy)
        geo = QRect(fx + box[0], fy + box[1], box[2] - box[0], box[3] - box[1])
        if geo != self.geometry():
            self.setGeometry(geo)

    def _head_top(self) -> tuple[float, float]:
        x, y = self._ctrl.foot
        return x + self._pose.dx, y + self._pose.dy - self._sprite.height * self._pose.sy - 4.0

    def _react(self, result: TickResult) -> None:
        x, y = result.foot
        size = max(10.0, min(26.0, self._sprite.height * 0.16))
        for effect in result.effects:
            if effect.at is None:
                hx, hy = self._head_top()
                origin = (hx, hy - size * 0.4)
            else:
                origin = (x + effect.at[0], y + effect.at[1])
            self._overlay.emit_effect(effect.kind, origin, effect.count, size)
        if result.say is not None and self._options.speech_bubbles:
            lines = [ln for ln in self._options.bubble_lines if ln.strip()]
            text = result.say or (self._rng.choice(lines) if lines else "")
            if text:
                self._overlay.say(text, self._head_top())
        self._overlay.follow(self._head_top())
        if result.sound and self._options.sounds and not self._options.quiet_mode:
            winapi.play_sound(paths.resource("sounds", f"{result.sound}.wav"))
        if result.settled:
            self.settled.emit(self.pet_id, self.feet_position())

    def _kick(self) -> None:
        """Something happened: tick now and go back to the fast frame rate."""
        if self._running and not self._paused:
            self.tick_once()
            self._timer.start(FAST_MS)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        feet = QPointF(-self._box[0] + self._frac[0], -self._box[1] + self._frac[1])
        self._sprite.paint(painter, feet, self._pose)
        painter.end()

    # ------------------------------------------------------------------ mouse

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.globalPosition()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        now = self._clock()
        pos = event.globalPosition()
        if not self._dragging:
            if (pos - self._press).manhattanLength() < QApplication.startDragDistance():
                return
            self._dragging = True
            fx, fy = self._ctrl.foot
            grab = (self._press.x() - fx - self._pose.dx, self._press.y() - fy - self._pose.dy)
            self._ctrl.drag_begin(grab, now)
            self._ctrl.drag_to((self._press.x(), self._press.y()), now)
        self._ctrl.drag_to((pos.x(), pos.y()), now)
        if not self._timer.isActive() or self._timer.interval() != FAST_MS:
            self._kick()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        now = self._clock()
        if self._dragging:
            self._dragging = False
            self._ctrl.drag_end(now)
        elif self._suppress_click:
            self._suppress_click = False
        elif self._press is not None:
            self._ctrl.click(now)
        self._press = None
        self._kick()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._ctrl.double_click(self._clock())
            self._suppress_click = True
            self._press = None
            self._kick()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        self.menuRequested.emit(self.pet_id, event.globalPos())

    def enterEvent(self, event) -> None:  # noqa: N802
        self._ctrl.hover(True, self._clock())
        self._kick()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._ctrl.hover(False, self._clock())


def _flags(always_on_top: bool) -> Qt.WindowType:
    flags = (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.Tool  # no taskbar button, no Alt+Tab entry
        | Qt.WindowType.NoDropShadowWindowHint
        | Qt.WindowType.WindowDoesNotAcceptFocus  # clicking the pet never steals focus from your app
    )
    if always_on_top:
        flags |= Qt.WindowType.WindowStaysOnTopHint
    return flags


def _screen_for(x: float, y: float) -> QScreen | None:
    """The screen the feet stand on (just above the point), or the nearest one."""
    screen = QGuiApplication.screenAt(QPoint(int(x), int(y) - 2))
    if screen is not None:
        return screen
    best, best_d = None, math.inf
    for s in QGuiApplication.screens():
        g = s.geometry()
        dx = max(g.left() - x, 0.0, x - (g.left() + g.width()))
        dy = max(g.top() - y, 0.0, y - (g.top() + g.height()))
        d = dx * dx + dy * dy
        if d < best_d:
            best, best_d = s, d
    return best or QGuiApplication.primaryScreen()


def _initial_foot(position: dict | None) -> tuple[float, float] | None:
    if not isinstance(position, dict):
        return None
    try:
        x, y = float(position["x"]), float(position["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _default_foot(width: float) -> tuple[float, float]:
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return 400.0, 400.0
    g = screen.availableGeometry()
    return float(g.x() + g.width()) - width * 0.75 - 24.0, float(g.y() + g.height())


__all__ = ["PetWindow", "PetLook", "EngineOptions", "FAST_MS", "SLOW_MS", "S"]
