"""Plain data shared by the pet's brain (controller) and body (window, renderer)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class S(Enum):
    IDLE = "idle"
    LOOK = "look"
    WALK = "walk"
    HOP = "hop"
    SIT = "sit"
    SLEEP = "sleep"
    REACT = "react"
    SPECIAL = "special"
    DRAG = "drag"
    FALL = "fall"
    LAND = "land"


@dataclass
class World:
    """What the pet knows about the screen it stands on (global logical px)."""

    floor_y: float
    min_x: float
    max_x: float
    cursor: tuple[float, float] | None = None


@dataclass
class Pose:
    """How to draw the picture this frame, relative to the feet.

    Scale (sx, sy) is about the feet; a negative sx mirrors (used for spins).
    rot is in degrees, clockwise, about `pivot` (relative to the feet; None =
    the feet). dx/dy move the drawing away from the feet point; dy < 0 is up.
    flip = the pet is facing left (the renderer combines it with the picture's
    own facing).
    """

    sx: float = 1.0
    sy: float = 1.0
    rot: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    flip: bool = False
    dim: float = 0.0
    alpha: float = 1.0
    pivot: tuple[float, float] | None = None
    state: str = "idle"  # what the pet is doing (an S value): the pixel-art look shows its frames
    t: float = 0.0  # seconds since it started doing that


@dataclass
class Effect:
    """A particle burst for the effects overlay."""

    kind: str  # "heart" | "sparkle" | "z" | "question" | "dust" | "note"
    count: int = 1
    at: tuple[float, float] | None = None  # relative to the feet; None = above the head


@dataclass
class TickResult:
    pose: Pose
    foot: tuple[float, float]  # feet point, global logical px
    fast: bool  # True -> ~30 FPS, False -> ~5 FPS
    effects: list[Effect] = field(default_factory=list)
    sound: str | None = None  # "pop" | "hop" | "land" | "wake"
    say: str | None = None  # speech bubble request ("" = pick a line)
    settled: bool = False  # the feet came to rest somewhere new: save the position
