"""Little bursts of hearts, sparkles, z's and dust. Pure; the overlay draws them.

Positions are global logical px, so a heart keeps rising from where it was
emitted even when the pet walks away.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

KINDS = ("heart", "sparkle", "z", "question", "dust", "note")
MAX_PARTICLES = 80


@dataclass
class Particle:
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    size: float  # px
    life: float  # seconds
    age: float = 0.0
    rot: float = 0.0  # degrees
    vrot: float = 0.0
    phase: float = 0.0
    alpha: float = 0.0
    scale: float = 0.0

    @property
    def done(self) -> bool:
        return self.age >= self.life


class ParticleSystem:
    def __init__(self) -> None:
        self.particles: list[Particle] = []

    def emit(self, kind: str, origin: tuple[float, float], count: int = 1, rng: random.Random | None = None, *, size: float = 18.0) -> None:
        """Start ``count`` particles of ``kind`` at ``origin``; ``size`` is a typical size in px."""
        if kind not in KINDS:
            kind = "sparkle"
        rng = rng or random.Random()
        ox, oy = origin
        for i in range(max(0, int(count))):
            spread = (i - (count - 1) / 2.0) if count > 1 else 0.0
            if kind == "heart":
                p = Particle(kind, ox + spread * size * 0.9 + rng.uniform(-4, 4), oy + rng.uniform(-6, 2),
                             rng.uniform(-14, 14), rng.uniform(-70, -45), size * rng.uniform(0.75, 1.1),
                             rng.uniform(1.2, 1.7), rot=rng.uniform(-12, 12))
            elif kind == "sparkle":
                angle = rng.uniform(math.pi * 1.05, math.pi * 1.95) if count > 1 else -math.pi / 2
                speed = rng.uniform(60, 140)
                p = Particle(kind, ox + rng.uniform(-6, 6), oy + rng.uniform(-6, 6),
                             math.cos(angle) * speed, math.sin(angle) * speed, size * rng.uniform(0.5, 0.9),
                             rng.uniform(0.6, 0.95), vrot=rng.uniform(-200, 200))
            elif kind == "z":
                p = Particle(kind, ox + rng.uniform(-3, 3), oy, rng.uniform(10, 18), rng.uniform(-26, -18),
                             size * rng.uniform(0.7, 0.9), rng.uniform(2.4, 3.0), rot=rng.uniform(-10, 5),
                             phase=rng.uniform(0, math.tau))
            elif kind == "question":
                p = Particle(kind, ox, oy, 0.0, -8.0, size * 1.2, 1.6)
            elif kind == "dust":
                direction = -1.0 if (i % 2 == 0) else 1.0
                p = Particle(kind, ox + direction * rng.uniform(4, 14), oy - rng.uniform(1, 4),
                             direction * rng.uniform(40, 90), rng.uniform(-22, -8), size * rng.uniform(0.35, 0.6),
                             rng.uniform(0.45, 0.7))
            else:  # note
                p = Particle(kind, ox + rng.uniform(-8, 8), oy, rng.uniform(-10, 18), rng.uniform(-50, -35),
                             size * rng.uniform(0.8, 1.0), rng.uniform(1.4, 1.9), rot=rng.uniform(-15, 15),
                             phase=rng.uniform(0, math.tau))
            self.particles.append(p)
        if len(self.particles) > MAX_PARTICLES:
            del self.particles[: len(self.particles) - MAX_PARTICLES]

    def update(self, dt: float) -> bool:
        """Advance by ``dt`` seconds; True while anything is still alive."""
        dt = min(max(dt, 0.0), 0.1)
        alive: list[Particle] = []
        for p in self.particles:
            p.age += dt
            if p.done:
                continue
            t = p.age / p.life
            if p.kind == "heart":
                p.vx *= 1.0 - 1.5 * dt
                p.x += (p.vx + math.sin(p.age * 6.0 + p.phase) * 12.0) * dt
                p.y += p.vy * dt
                p.scale = _pop(t, 0.18)
                p.alpha = _fade(t, 0.1, 0.65)
            elif p.kind == "sparkle":
                p.vx *= 1.0 - 3.0 * dt
                p.vy = p.vy * (1.0 - 3.0 * dt) + 30.0 * dt
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.rot += p.vrot * dt
                p.scale = math.sin(math.pi * t) * (0.85 + 0.15 * math.sin(p.age * 25.0))
                p.alpha = _fade(t, 0.05, 0.5)
            elif p.kind == "z":
                p.x += (p.vx + math.sin(p.age * 2.2 + p.phase) * 8.0) * dt
                p.y += p.vy * dt
                p.scale = 0.55 + 0.55 * min(1.0, t * 1.6)
                p.alpha = _fade(t, 0.15, 0.6) * 0.9
            elif p.kind == "question":
                p.y += p.vy * dt * (1.0 - t)
                p.scale = _pop(t, 0.15)
                p.alpha = _fade(t, 0.08, 0.7)
            elif p.kind == "dust":
                p.vx *= 1.0 - 4.0 * dt
                p.vy *= 1.0 - 3.0 * dt
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.scale = 0.6 + 0.8 * t
                p.alpha = (1.0 - t) * 0.55
            else:  # note
                p.x += (p.vx + math.sin(p.age * 5.0 + p.phase) * 10.0) * dt
                p.y += p.vy * dt
                p.scale = _pop(t, 0.15)
                p.alpha = _fade(t, 0.1, 0.6)
            alive.append(p)
        self.particles = alive
        return bool(alive)

    @property
    def active(self) -> bool:
        return bool(self.particles)

    @property
    def needs_smooth(self) -> bool:
        """True while anything but slow z's is alive (they look fine at a low frame rate)."""
        return any(p.kind != "z" for p in self.particles)

    def clear(self) -> None:
        self.particles.clear()


def _pop(t: float, grow: float) -> float:
    """Scale that pops in with a little overshoot over the first ``grow`` of the life."""
    if t >= grow:
        return 1.0
    u = t / grow
    c = 1.70158
    return max(0.0, 1.0 + (c + 1.0) * (u - 1.0) ** 3 + c * (u - 1.0) ** 2)


def _fade(t: float, fade_in: float, fade_out_from: float) -> float:
    if t < fade_in:
        return t / fade_in
    if t > fade_out_from:
        return max(0.0, 1.0 - (t - fade_out_from) / (1.0 - fade_out_from))
    return 1.0
