"""Easing curves and small physics helpers. Pure; no Qt."""
from __future__ import annotations

import math
from dataclasses import replace

from engine.pose import Pose


def clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else 1.0 if t >= 1.0 else t


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_sine(t: float) -> float:
    return -(math.cos(math.pi * clamp01(t)) - 1.0) / 2.0


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - clamp01(t)) ** 3


def ease_in_cubic(t: float) -> float:
    return clamp01(t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0


def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    t = clamp01(t)
    c3 = overshoot + 1.0
    return 1.0 + c3 * (t - 1.0) ** 3 + overshoot * (t - 1.0) ** 2


def ease_out_elastic(t: float) -> float:
    t = clamp01(t)
    if t in (0.0, 1.0):
        return t
    return 2.0 ** (-10.0 * t) * math.sin((t * 10.0 - 0.75) * (2.0 * math.pi) / 3.0) + 1.0


def bump(t: float) -> float:
    """0 -> 1 -> 0 over t in 0..1, with zero slope at both ends."""
    t = clamp01(t)
    return math.sin(math.pi * t) ** 2


class Spring:
    """A damped scalar spring (semi-implicit Euler, stable at frame-sized steps)."""

    def __init__(self, value: float = 0.0, target: float | None = None, stiffness: float = 300.0, damping: float = 18.0) -> None:
        self.value = value
        self.target = value if target is None else target
        self.velocity = 0.0
        self.stiffness = stiffness
        self.damping = damping

    def step(self, dt: float) -> float:
        remaining = max(0.0, dt)
        while remaining > 1e-9:
            h = min(remaining, 1.0 / 240.0)
            accel = -self.stiffness * (self.value - self.target) - self.damping * self.velocity
            self.velocity += accel * h
            self.value += self.velocity * h
            remaining -= h
        return self.value

    def settled(self, eps: float = 1e-3) -> bool:
        return abs(self.value - self.target) < eps and abs(self.velocity) < eps * 10.0


class Pendulum:
    """A damped pendulum hanging from a moving pivot.

    ``angle`` is the body's rotation about the pivot in radians, in QPainter's
    sense on a y-down screen: positive = clockwise, which swings the hanging
    body's lower end to the LEFT. The pivot's acceleration (screen px/s^2, y
    down) drives it: carry the pivot to the right quickly and the body lags
    behind to the left (angle > 0).
    """

    def __init__(self, length: float, gravity: float = 2600.0, damping: float = 3.2, limit: float = math.radians(75)) -> None:
        self.length = max(1.0, length)
        self.gravity = gravity
        self.damping = damping
        self.limit = limit
        self.angle = 0.0
        self.velocity = 0.0

    def step(self, dt: float, ax: float = 0.0, ay: float = 0.0) -> float:
        remaining = max(0.0, dt)
        while remaining > 1e-9:
            h = min(remaining, 1.0 / 240.0)
            # Body centre relative to the pivot: (-L sin a, L cos a). In the
            # pivot's frame gravity is reduced by its downward acceleration.
            g = max(0.0, self.gravity - ay)
            accel = (
                -(g / self.length) * math.sin(self.angle)
                + (ax / self.length) * math.cos(self.angle)
                - self.damping * self.velocity
            )
            self.velocity += accel * h
            self.angle += self.velocity * h
            if abs(self.angle) > self.limit:
                self.angle = math.copysign(self.limit, self.angle)
                self.velocity *= -0.3
            remaining -= h
        return self.angle


def blend(a: Pose, b: Pose, t: float) -> Pose:
    """A pose between ``a`` (t=0) and ``b`` (t=1)."""
    t = clamp01(t)
    return replace(
        b,
        sx=lerp(a.sx, b.sx, t),
        sy=lerp(a.sy, b.sy, t),
        rot=lerp(a.rot, b.rot, t),
        dx=lerp(a.dx, b.dx, t),
        dy=lerp(a.dy, b.dy, t),
        flip=a.flip if t < 0.5 else b.flip,
        dim=lerp(a.dim, b.dim, t),
        alpha=lerp(a.alpha, b.alpha, t),
        pivot=b.pivot if b.pivot is not None else a.pivot,
    )
