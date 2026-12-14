"""Generate the sample pictures PetMaker is tested with.

All artwork is original and drawn from code (numpy + Pillow only) with fixed
random seeds, so every run writes the same files:

    .venv\\Scripts\\python.exe tools\\make_samples.py              # everything
    .venv\\Scripts\\python.exe tools\\make_samples.py 01 03 tricky  # a selection

See samples/README.md for what each picture is meant to test.
"""
from __future__ import annotations

import argparse
import io
import logging
import math
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

log = logging.getLogger("make_samples")

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
TRICKY = SAMPLES / "tricky"

Array = np.ndarray
Box = tuple[float, float, float, float]
ColorFn = Callable[[Array, Array], Array]


# =============================================================================
# Small helpers
# =============================================================================

def hexrgb(value: str) -> Array:
    """'#RRGGBB' -> float32 RGB in 0..1."""
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def smoothstep(e0: float, e1: float, x: Array) -> Array:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(c0: Array, c1: Array, t: Array | float) -> Array:
    """Blend colours; ``t`` may be an array (a colour axis is appended)."""
    t = np.asarray(t, dtype=np.float32)
    return c0 + (c1 - c0) * t[..., None]


def to_uint8(arr: Array) -> Array:
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def from_uint8(img: Image.Image) -> Array:
    return np.asarray(img, dtype=np.float32) / 255.0


def blur(arr: Array, radius: float) -> Array:
    """Gaussian blur of a float 0..1 image (H,W) or (H,W,3) via Pillow (8-bit inside)."""
    if radius <= 0:
        return arr
    img = Image.fromarray(to_uint8(arr))
    return from_uint8(img.filter(ImageFilter.GaussianBlur(radius)))


def blur_mask(mask: Array, radius: float) -> Array:
    """Blur a 0..1 mask with 16-bit-ish precision (two 8-bit passes on value and remainder)."""
    if radius <= 0:
        return mask
    scaled = np.clip(mask, 0.0, 1.0) * 255.0
    coarse = np.floor(scaled)
    fine = scaled - coarse
    a = Image.fromarray(coarse.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
    b = Image.fromarray(to_uint8(fine)).filter(ImageFilter.GaussianBlur(radius))
    return (np.asarray(a, np.float32) + np.asarray(b, np.float32) / 255.0) / 255.0


def value_noise(height: int, width: int, cell: float, rng: np.random.Generator) -> Array:
    """Smooth noise in roughly -1..1 with features about ``cell`` pixels wide."""
    gh = max(2, int(math.ceil(height / cell)) + 3)
    gw = max(2, int(math.ceil(width / cell)) + 3)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    big = Image.fromarray(grid, "F").resize(
        (int(gw * cell), int(gh * cell)), Image.Resampling.BICUBIC
    )
    arr = np.asarray(big, dtype=np.float32)
    oy = int(rng.integers(0, max(1, arr.shape[0] - height)))
    ox = int(rng.integers(0, max(1, arr.shape[1] - width)))
    return arr[oy : oy + height, ox : ox + width] * 0.7


def fbm(height: int, width: int, cell: float, rng: np.random.Generator, octaves: int = 4) -> Array:
    total = np.zeros((height, width), np.float32)
    amp, norm = 1.0, 0.0
    for _ in range(octaves):
        total += amp * value_noise(height, width, max(1.0, cell), rng)
        norm += amp
        amp *= 0.5
        cell /= 2.0
    return total / norm


def grid_xy(height: int, width: int, box: Box | None = None) -> tuple[Array, Array]:
    """Pixel-centre coordinates: x (1, W) and y (H, 1)."""
    x0, y0 = (box[0], box[1]) if box else (0.0, 0.0)
    x = (np.arange(width, dtype=np.float32) + 0.5 + x0)[None, :]
    y = (np.arange(height, dtype=np.float32) + 0.5 + y0)[:, None]
    return x, y


# =============================================================================
# 2-D signed distance shapes (negative inside), in output pixels
# =============================================================================

def _box_union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _box_inter(a: Box, b: Box) -> Box:
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _box_grow(a: Box, r: float) -> Box:
    return a[0] - r, a[1] - r, a[2] + r, a[3] + r


def _smin(a: Array, b: Array, k: float) -> Array:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


@dataclass(frozen=True)
class Shape:
    fn: Callable[[Array, Array], Array]
    box: Box

    def sdf(self, x: Array, y: Array) -> Array:
        return self.fn(x, y)

    def __or__(self, other: Shape) -> Shape:
        return Shape(lambda x, y: np.minimum(self.fn(x, y), other.fn(x, y)), _box_union(self.box, other.box))

    def __and__(self, other: Shape) -> Shape:
        return Shape(lambda x, y: np.maximum(self.fn(x, y), other.fn(x, y)), _box_inter(self.box, other.box))

    def __sub__(self, other: Shape) -> Shape:
        return Shape(lambda x, y: np.maximum(self.fn(x, y), -other.fn(x, y)), self.box)

    def grow(self, r: float) -> Shape:
        return Shape(lambda x, y: self.fn(x, y) - r, _box_grow(self.box, max(r, 0.0)))

    def blend(self, other: Shape, k: float) -> Shape:
        """Smooth union (a soft fillet of size ``k`` where the shapes meet)."""
        return Shape(lambda x, y: _smin(self.fn(x, y), other.fn(x, y), k), _box_grow(_box_union(self.box, other.box), k))

    def moved(self, dx: float, dy: float) -> Shape:
        b = self.box
        return Shape(lambda x, y: self.fn(x - dx, y - dy), (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy))


def union(shapes: Sequence[Shape]) -> Shape:
    out = shapes[0]
    for s in shapes[1:]:
        out = out | s
    return out


def circle(cx: float, cy: float, r: float) -> Shape:
    return Shape(lambda x, y: np.hypot(x - cx, y - cy) - r, (cx - r, cy - r, cx + r, cy + r))


def ellipse(cx: float, cy: float, rx: float, ry: float, angle: float = 0.0) -> Shape:
    """Ellipse rotated clockwise by ``angle`` degrees (approximate distance, exact edge)."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)

    def fn(x: Array, y: Array) -> Array:
        dx, dy = x - cx, y - cy
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        k0 = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
        k1 = np.sqrt((u / (rx * rx)) ** 2 + (v / (ry * ry)) ** 2)
        return np.where(k1 > 1e-9, k0 * (k0 - 1.0) / np.maximum(k1, 1e-9), -min(rx, ry))

    ex, ey = math.hypot(rx * ca, ry * sa), math.hypot(rx * sa, ry * ca)
    return Shape(fn, (cx - ex, cy - ey, cx + ex, cy + ey))


def capsule(x0: float, y0: float, x1: float, y1: float, r: float) -> Shape:
    ex, ey = x1 - x0, y1 - y0
    ee = max(ex * ex + ey * ey, 1e-9)

    def fn(x: Array, y: Array) -> Array:
        wx, wy = x - x0, y - y0
        t = np.clip((wx * ex + wy * ey) / ee, 0.0, 1.0)
        return np.hypot(wx - ex * t, wy - ey * t) - r

    return Shape(fn, (min(x0, x1) - r, min(y0, y1) - r, max(x0, x1) + r, max(y0, y1) + r))


def polyline(points: Sequence[tuple[float, float]], width: float) -> Shape:
    """A stroke with round caps and joins."""
    out = capsule(*points[0], *points[1], width / 2.0)
    for p, q in zip(points[1:-1], points[2:]):
        out = out | capsule(*p, *q, width / 2.0)
    return out


def bezier(*pts: tuple[float, float], n: int = 24) -> list[tuple[float, float]]:
    """Points along a quadratic (3 points) or cubic (4 points) Bezier curve."""
    p = np.array(pts, dtype=np.float64)
    t = np.linspace(0.0, 1.0, n)[:, None]
    if len(p) == 3:
        out = (1 - t) ** 2 * p[0] + 2 * (1 - t) * t * p[1] + t**2 * p[2]
    else:
        out = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
    return [(float(a), float(b)) for a, b in out]


def polygon(points: Sequence[tuple[float, float]]) -> Shape:
    pts = np.array(points, dtype=np.float32)

    def fn(x: Array, y: Array) -> Array:
        d = (x - pts[0, 0]) ** 2 + (y - pts[0, 1]) ** 2
        sign = np.ones_like(d)
        for i in range(len(pts)):
            vi, vj = pts[i], pts[i - 1]
            ex, ey = vj[0] - vi[0], vj[1] - vi[1]
            wx, wy = x - vi[0], y - vi[1]
            t = np.clip((wx * ex + wy * ey) / max(ex * ex + ey * ey, 1e-9), 0.0, 1.0)
            bx, by = wx - ex * t, wy - ey * t
            d = np.minimum(d, bx * bx + by * by)
            c1, c2, c3 = y >= vi[1], y < vj[1], ex * wy > ey * wx
            sign = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -sign, sign)
        return sign * np.sqrt(d)

    return Shape(fn, (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())))


def rounded_box(cx: float, cy: float, hw: float, hh: float, r: float, angle: float = 0.0) -> Shape:
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)

    def fn(x: Array, y: Array) -> Array:
        dx, dy = x - cx, y - cy
        u = np.abs(dx * ca + dy * sa) - hw + r
        v = np.abs(-dx * sa + dy * ca) - hh + r
        return np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0) - r

    ext = math.hypot(hw, hh)
    return Shape(fn, (cx - ext, cy - ext, cx + ext, cy + ext))


def leaf(cx: float, cy: float, length: float, width: float, angle: float) -> Shape:
    """A pointed leaf (lens shape) along ``angle`` degrees."""
    half_l, half_w = length / 2.0, width / 2.0
    radius = (half_l * half_l + half_w * half_w) / (2.0 * half_w)
    off = radius - half_w
    a = math.radians(angle)
    nx, ny = -math.sin(a), math.cos(a)
    return circle(cx + nx * off, cy + ny * off, radius) & circle(cx - nx * off, cy - ny * off, radius)


# =============================================================================
# Supersampled canvas for the illustrations
# =============================================================================

class Canvas:
    """Premultiplied float RGBA drawn ``ss`` times larger, then downsampled with LANCZOS."""

    def __init__(self, width: int, height: int, ss: int = 4, background: str | None = None) -> None:
        self.width, self.height, self.ss = width, height, ss
        self.rgb = np.zeros((height * ss, width * ss, 3), dtype=np.float32)
        self.alpha = np.zeros((height * ss, width * ss), dtype=np.float32)
        if background:
            self.rgb[:] = hexrgb(background)
            self.alpha[:] = 1.0

    def _window(self, box: Box) -> tuple[tuple[slice, slice], Array, Array] | None:
        s = self.ss
        x0 = max(0, int(math.floor(box[0] * s)) - 2)
        y0 = max(0, int(math.floor(box[1] * s)) - 2)
        x1 = min(self.width * s, int(math.ceil(box[2] * s)) + 2)
        y1 = min(self.height * s, int(math.ceil(box[3] * s)) + 2)
        if x0 >= x1 or y0 >= y1:
            return None
        x = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / s)[None, :]
        y = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / s)[:, None]
        return (slice(y0, y1), slice(x0, x1)), x, y

    def fill(self, shape: Shape, color: str | Array | ColorFn, opacity: float = 1.0, soft: float = 0.0) -> None:
        """Paint ``shape``; ``soft`` widens the anti-aliased edge (output pixels)."""
        window = self._window(_box_grow(shape.box, soft + 1.0))
        if window is None:
            return
        sl, x, y = window
        ramp = 1.0 / self.ss + soft
        cover = np.clip(0.5 - shape.sdf(x, y) / ramp, 0.0, 1.0) * opacity
        if callable(color):
            col = np.asarray(color(x, y), dtype=np.float32)
        else:
            col = hexrgb(color) if isinstance(color, str) else np.asarray(color, dtype=np.float32)
        cover3 = cover[..., None]
        self.rgb[sl] = col * cover3 + self.rgb[sl] * (1.0 - cover3)
        self.alpha[sl] = cover + self.alpha[sl] * (1.0 - cover)

    def image(self) -> Image.Image:
        big = np.empty(self.alpha.shape + (4,), dtype=np.uint8)
        inv = 1.0 / np.maximum(self.alpha, 1e-6)
        for c in range(3):
            big[..., c] = to_uint8(self.rgb[..., c] * inv)
        big[..., 3] = to_uint8(self.alpha)
        img = Image.fromarray(big, "RGBA")
        if self.ss > 1:
            img = img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        return img


def linear(p0: tuple[float, float], p1: tuple[float, float], stops: Sequence[tuple[float, str]]) -> ColorFn:
    """A linear gradient through colour stops [(t, '#hex'), ...]."""
    ts = np.array([t for t, _ in stops], dtype=np.float32)
    cs = np.stack([hexrgb(c) for _, c in stops])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dd = dx * dx + dy * dy

    def fn(x: Array, y: Array) -> Array:
        t = np.clip(((x - p0[0]) * dx + (y - p0[1]) * dy) / dd, 0.0, 1.0)
        return np.stack([np.interp(t, ts, cs[:, c]) for c in range(3)], axis=-1).astype(np.float32)

    return fn


def eye(c: Canvas, cx: float, cy: float, rx: float, ry: float, ink: str, shine: str = "#FFFFFF") -> None:
    """A glossy cartoon eye: a dark oval with a big and a small highlight."""
    c.fill(ellipse(cx, cy, rx, ry), ink)
    c.fill(circle(cx - rx * 0.32, cy - ry * 0.36, rx * 0.36), shine)
    c.fill(circle(cx + rx * 0.30, cy + ry * 0.30, rx * 0.17), shine, opacity=0.9)


# =============================================================================
# 01 - a cute mochi with a sprout, on transparency
# =============================================================================

def draw_mochi(c: Canvas, ox: float = 0.0, oy: float = 0.0, sx: float = 1.0, sy: float = 1.0,
               palette: dict[str, str] | None = None, blink: bool = False, sprout: bool = True) -> None:
    """The mochi character in a 600x700 frame (scaled/moved for other uses)."""
    p = {
        "light": "#FFE6EA", "mid": "#FFCFD8", "shadow": "#EDA9BC", "feet": "#E9A3B6",
        "ink": "#3B2A35", "mouth": "#7A3E4C", "blush": "#FF8FA6",
        "leaf_light": "#9EDB7A", "leaf_dark": "#4FA055", "stem": "#5DA35A",
    }
    if palette:
        p.update(palette)

    def X(v: float) -> float:
        return ox + v * sx

    def Y(v: float) -> float:
        return oy + v * sy

    body = ellipse(X(300), Y(420), 232 * sx, 210 * sy).blend(ellipse(X(300), Y(540), 252 * sx, 118 * sy), 70 * sy)
    feet = ellipse(X(218), Y(648), 46 * sx, 26 * sy) | ellipse(X(382), Y(648), 46 * sx, 26 * sy)
    c.fill(feet, p["feet"], soft=1.2)

    light_dir = linear((X(150), Y(250)), (X(440), Y(700)), [(0.0, p["light"]), (0.45, p["mid"]), (1.0, p["shadow"])])

    def body_color(x: Array, y: Array) -> Array:
        col = light_dir(x, y)
        rim = smoothstep(-46.0 * sy, 0.0, body.sdf(x, y))
        lower = smoothstep(Y(380), Y(640), y)
        return col * (1.0 - 0.10 * (rim * lower))[..., None]

    c.fill(body, body_color, soft=1.4)
    c.fill(ellipse(X(205), Y(300), 78 * sx, 44 * sy, -32), "#FFFFFF", opacity=0.55, soft=26 * sx)
    c.fill(ellipse(X(196), Y(286), 26 * sx, 14 * sy, -32), "#FFFFFF", opacity=0.8, soft=5 * sx)

    if sprout:
        c.fill(polyline(bezier((X(300), Y(218)), (X(292), Y(182)), (X(306), Y(140))), 11 * sx), p["stem"])
        for cx, cy, ang in ((256, 142, -28), (350, 128, 22)):
            shape = leaf(X(cx), Y(cy), 104 * sx, 50 * sy, ang)
            grad = linear((X(cx - 30), Y(cy - 30)), (X(cx + 30), Y(cy + 30)), [(0.0, p["leaf_light"]), (1.0, p["leaf_dark"])])
            c.fill(shape, grad, soft=0.8)
            a = math.radians(ang)
            dx, dy = math.cos(a) * 36 * sx, math.sin(a) * 36 * sy
            c.fill(polyline([(X(cx) - dx, Y(cy) - dy), (X(cx) + dx, Y(cy) + dy)], 3.2 * sx), p["leaf_dark"], opacity=0.55)

    for cx in (236, 364):
        c.fill(ellipse(X(cx + (-42 if cx < 300 else 42)), Y(478), 36 * sx, 21 * sy), p["blush"], opacity=0.5, soft=9 * sx)
        if blink:
            arc = bezier((X(cx - 19), Y(432)), (X(cx), Y(414)), (X(cx + 19), Y(432)))
            c.fill(polyline(arc, 7 * sx), p["ink"])
        else:
            eye(c, X(cx), Y(428), 18 * sx, 25 * sy, p["ink"])
    mouth = bezier((X(284), Y(466)), (X(292), Y(478)), (X(300), Y(468))) + bezier((X(300), Y(468)), (X(308), Y(478)), (X(316), Y(466)))
    c.fill(polyline(mouth, 5 * sx), p["mouth"])


def make_01(out: Path) -> None:
    c = Canvas(600, 700, ss=4)
    draw_mochi(c)
    c.image().save(out / "01_transparent_pet.png", optimize=True)


# =============================================================================
# 02 - an outlined cartoon bird on a flat teal background
# =============================================================================

def draw_bird(c: Canvas, ox: float = 0.0, oy: float = 0.0, scale: float = 1.0) -> None:
    """A round coral bird with a white face and belly, in an 800x900 frame."""
    ink, coral, coral_shade, white = "#2E2238", "#FF8C69", "#EC6F55", "#FFFFFF"

    def P(x: float, y: float) -> tuple[float, float]:
        return ox + x * scale, oy + y * scale

    def S(v: float) -> float:
        return v * scale

    outline, inner_line = S(10), S(7)
    body = ellipse(*P(400, 525), S(262), S(280))
    tuft = ellipse(*P(374, 252), S(20), S(50), -24) | ellipse(*P(404, 238), S(21), S(58), 4) | ellipse(*P(436, 256), S(19), S(46), 32)
    head = body.blend(tuft, S(22))
    # Wings: the left one rests against the body, the right one is raised in a wave.
    wing_l = ellipse(*P(150, 600), S(54), S(100), 22)
    wing_r = ellipse(*P(668, 452), S(52), S(100), 42)

    def foot(ax: float) -> Shape:
        ankle = P(ax, 798)
        toes = [P(ax - 36, 858), P(ax, 866), P(ax + 36, 858)]
        return union([capsule(*ankle, *t, S(13)) for t in toes])

    feet = foot(332) | foot(468)
    c.fill((head | wing_l | wing_r | feet).grow(outline), ink)
    c.fill(feet, "#F7954A")
    shaded = linear(P(260, 300), P(560, 800), [(0.0, "#FF9E7E"), (1.0, coral)])
    c.fill(head, shaded)
    c.fill(body - ellipse(*P(372, 492), S(268), S(282)), coral_shade)
    c.fill(ellipse(*P(258, 350), S(44), S(22), -42), white, opacity=0.55)

    belly = ellipse(*P(400, 640), S(178), S(150)).blend(ellipse(*P(400, 448), S(150), S(104)), S(60))
    c.fill(belly.grow(inner_line), ink)
    c.fill(belly, linear(P(400, 600), P(400, 790), [(0.0, white), (1.0, "#F2ECF1")]))

    for wing, tint in ((wing_l, coral_shade), (wing_r, coral_shade)):
        c.fill(wing.grow(inner_line), ink)
        c.fill(wing, tint)

    for ex in (343, 457):
        eye(c, *P(ex, 440), S(21), S(29), ink)
    for bx in (298, 502):
        c.fill(ellipse(*P(bx, 492), S(30), S(17)), "#FF9DA8", opacity=0.9)
    beak = polygon([P(382, 468), P(418, 468), P(400, 494)])
    c.fill(beak.grow(S(5) + inner_line), ink)
    c.fill(beak.grow(S(5)), "#FFC447")


def make_02(out: Path) -> None:
    c = Canvas(800, 900, ss=3, background="#2A9D8F")
    draw_bird(c)
    c.image().convert("RGB").save(out / "02_cartoon_on_color.png", optimize=True)


# =============================================================================
# 06 - a tiny pixel-art chick (24 x 28)
# =============================================================================

TINY_CHICK = (
    "........................",
    "........................",
    ".........o...o..........",
    "........oyo.oyo.........",
    ".........oyoyyo.........",
    ".........oyyyo..........",
    "........oooyyooo........",
    "......ooyyyyyyyyoo......",
    ".....oyyyyyyyyyyyyo.....",
    "....oyllwyyyyyyyyyyo....",
    "...oyllyyyyyyyyyyyyyo...",
    "..oyylyyyyyyyyyyyyyyyo..",
    "..oyyyyweyyyyyyweyyyyo..",
    "..oyyyyeeyyyyyyeeyyyyo..",
    ".oyyyppyyyybbyyyyppyyyo.",
    ".oyyyyyyyybbbbyyyyyyyyo.",
    ".oyddyyyyyyBByyyyyyddyo.",
    "..odddyyyyyyyyyyyydddo..",
    "..oyddyyyyyyyyyyyyddyo..",
    "..oyyyyyyyyyyyyyyyyyso..",
    "...oyyyyyyyyyyyyyssso...",
    "....osyyyyyyyyysssso....",
    ".....ossyyyyyssssso.....",
    "......osssssssssso......",
    ".......oooooooooo.......",
    ".......ofo....ofo.......",
    "......offfo..offfo......",
    ".......ooo....ooo.......",
)
TINY_COLORS = {
    "o": (74, 48, 38), "y": (255, 214, 79), "l": (255, 240, 165), "w": (255, 255, 255),
    "s": (240, 176, 62), "d": (226, 150, 48), "e": (46, 30, 28), "b": (247, 134, 52),
    "B": (214, 98, 40), "p": (250, 150, 140), "f": (240, 126, 48),
}


def make_06(out: Path) -> None:
    rows = TINY_CHICK
    if len({len(r) for r in rows}) != 1:
        raise ValueError("TINY_CHICK rows must all be the same width")
    img = Image.new("RGBA", (len(rows[0]), len(rows)), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in TINY_COLORS:
                img.putpixel((x, y), (*TINY_COLORS[ch], 255))
    img.save(out / "06_tiny_sprite.png", optimize=True)


# =============================================================================
# 07 - a fluffy white sheep sticker on white, saved as a rough JPEG
# =============================================================================

def draw_sheep(c: Canvas) -> None:
    ink, wool_shade, face, ear_in = "#2F2A35", "#E9E6F0", "#7B6669", "#F2A7B4"
    outline = 9.0
    core = ellipse(486, 438, 250, 168)
    bumps = []
    for i in range(14):
        t = 2 * math.pi * i / 14 + 0.12
        r = 74 + 10 * math.sin(i * 2.3)
        bumps.append(circle(486 + 252 * math.cos(t), 438 + 166 * math.sin(t), r))
    wool = core | union(bumps)
    legs = union([rounded_box(x, 640, 22, 70, 20) for x in (372, 446, 548, 622)])
    tail = circle(768, 392, 40) | circle(790, 428, 30)
    head = ellipse(258, 402, 100, 120, -10)
    ears = ellipse(158, 356, 60, 26, 24) | ellipse(356, 336, 60, 26, -24)
    tuft = circle(214, 296, 36) | circle(256, 278, 40) | circle(300, 294, 36)
    c.fill((wool | legs | tail | head | ears | tuft).grow(outline), ink)
    c.fill(legs, "#5E4F55")
    c.fill(union([rounded_box(x, 694, 22, 16, 12) for x in (372, 446, 548, 622)]), "#3E3438")
    c.fill(tail, "#FFFFFF")
    c.fill(wool.grow(outline), ink)
    c.fill(wool, "#FFFFFF")
    c.fill(wool - wool.moved(-10, -26), wool_shade)  # soft shade along the lower edge
    c.fill(ears.grow(outline), ink)
    c.fill(ears, face)
    c.fill(ellipse(162, 358, 38, 13, 24) | ellipse(352, 338, 38, 13, -24), ear_in)
    c.fill(head.grow(outline), ink)
    c.fill(head, linear((210, 320), (300, 520), [(0.0, "#8A7477"), (1.0, face)]))
    c.fill(tuft.grow(outline), ink)
    c.fill(tuft, "#FFFFFF")
    for ex in (222, 296):
        c.fill(ellipse(ex, 400, 19, 23), "#FFFFFF")
        eye(c, ex + 3, 404, 12, 16, ink)
    c.fill(ellipse(198, 452, 20, 11), "#F59AAB", opacity=0.75)
    c.fill(ellipse(322, 448, 20, 11), "#F59AAB", opacity=0.75)
    nose = polygon([(244, 448), (272, 448), (258, 464)])
    c.fill(nose.grow(4), "#F2A7B4")
    smile = bezier((240, 478), (249, 488), (258, 478)) + bezier((258, 478), (267, 488), (276, 478))
    c.fill(polyline(smile, 4.5), ink)


def make_07(out: Path) -> None:
    c = Canvas(900, 800, ss=3, background="#FFFFFF")
    draw_sheep(c)
    c.image().convert("RGB").save(out / "07_sticker_white.jpg", quality=70)


# =============================================================================
# 08 - an animated GIF: the mochi bounces (transparent background)
# =============================================================================

MINT = {
    "light": "#E6FFF5", "mid": "#B8F0DB", "shadow": "#7ED0B3", "feet": "#74C3A6",
    "blush": "#FF9EB3", "leaf_light": "#FFD36E", "leaf_dark": "#F2A13B", "stem": "#E89B3A",
}


def make_08(out: Path) -> None:
    width, height, floor = 240, 300, 292
    poses = [  # (scale x, scale y, lift above the floor, blink)
        (0.36, 0.36, 0, False),
        (0.41, 0.31, 0, False),
        (0.33, 0.40, 38, False),
        (0.36, 0.36, 0, True),
    ]
    frames = []
    for sx, sy, lift, blink in poses:
        c = Canvas(width, height, ss=4)
        draw_mochi(c, ox=width / 2 - 300 * sx, oy=floor - lift - 674 * sy, sx=sx, sy=sy, palette=MINT, blink=blink)
        frames.append(c.image())
    save_transparent_gif(frames, out / "08_animated.gif", durations=[260, 110, 160, 380])


def save_transparent_gif(frames: list[Image.Image], path: Path, durations: list[int]) -> None:
    """GIF with one shared palette; index 0 is fully transparent (alpha < 128)."""
    solid_pixels = np.concatenate(
        [np.asarray(f)[np.asarray(f)[..., 3] >= 128][:, :3] for f in frames]
    )
    sample = Image.fromarray(solid_pixels.reshape(1, -1, 3), "RGB")
    reference = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    colors = reference.getpalette()[: 255 * 3]
    colors += [0] * (255 * 3 - len(colors))
    palette = [0, 0, 0] + colors
    out_frames = []
    for f in frames:
        idx = np.asarray(f.convert("RGB").quantize(palette=reference, dither=Image.Dither.NONE), dtype=np.uint8)
        idx = idx + 1
        idx[np.asarray(f)[..., 3] < 128] = 0
        frame = Image.fromarray(idx, "P")
        frame.putpalette(palette)
        frame.info["transparency"] = 0
        out_frames.append(frame)
    out_frames[0].save(
        path, save_all=True, append_images=out_frames[1:], duration=durations,
        loop=0, disposal=2, transparency=0, optimize=False,
    )


# =============================================================================
# 09 - a round bee with see-through wings, as a lossy WebP with alpha
# =============================================================================

def draw_bee(c: Canvas) -> None:
    """A round bee with see-through wings, in a 520x500 frame."""
    ink = "#4A3428"
    wings = [ellipse(178, 150, 66, 104, -34), ellipse(342, 150, 66, 104, 34)]
    for w in wings:
        c.fill(w, "#D8F1FF", opacity=0.5, soft=1.0)
        c.fill(w - w.grow(-5), "#8EC9EA", opacity=0.8)
    for x0, y0, x1, y1 in ((178, 226, 150, 80), (342, 226, 370, 80)):
        c.fill(polyline(bezier((x0, y0), ((x0 + x1) / 2 + (8 if x0 < 260 else -8), (y0 + y1) / 2), (x1, y1)), 3), "#8EC9EA", opacity=0.6)
    for x0, x1 in ((222, 180), (298, 340)):
        c.fill(polyline(bezier((x0, 180), ((x0 + x1) / 2, 120), (x1, 78)), 8), ink)
        c.fill(circle(x1, 72, 15), ink)
        c.fill(circle(x1 - 5, 66, 5), "#FFFFFF", opacity=0.7)
    body = ellipse(260, 300, 166, 150)
    feet = ellipse(222, 452, 26, 14) | ellipse(298, 452, 26, 14)
    c.fill((body | feet).grow(6), ink)
    c.fill(feet, ink)
    c.fill(body, linear((150, 170), (380, 450), [(0.0, "#FFE98F"), (0.5, "#FFCC3E"), (1.0, "#F2A42E")]))
    for top in (336, 388):
        band = ellipse(260, top - 90 + 34, 250, 96) - ellipse(260, top - 90, 250, 96)
        c.fill(band & body, ink)
    c.fill(ellipse(196, 214, 46, 24, -30), "#FFFFFF", opacity=0.5, soft=10)
    for ex in (212, 308):
        eye(c, ex, 272, 17, 23, ink)
        c.fill(ellipse(ex + (-36 if ex < 260 else 36), 312, 24, 13), "#FF8F8F", opacity=0.55, soft=4)
    smile = bezier((244, 304), (260, 320), (276, 304))
    c.fill(polyline(smile, 5.5), ink)


def make_09(out: Path) -> None:
    c = Canvas(520, 500, ss=4)
    draw_bee(c)
    c.image().save(out / "09_lossy.webp", quality=72, method=4)


# =============================================================================
# Photo helpers (03, 04, 05): simple shading, depth of field, camera finish
# =============================================================================

def unit(x: Array, y: Array, z: Array) -> tuple[Array, Array, Array]:
    n = np.sqrt(x * x + y * y + z * z) + 1e-9
    return x / n, y / n, z / n


def light_dir(x: float, y: float, z: float) -> tuple[float, float, float]:
    """A light direction in camera space: x right, y down, z toward the viewer."""
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


def sample_tex(tex: Array, tx: Array, ty: Array) -> Array:
    """Bilinear lookup into a tiling 2-D texture at fractional texel coordinates."""
    th, tw = tex.shape
    tx = np.mod(tx, tw)
    ty = np.mod(ty, th)
    x0 = np.floor(tx).astype(np.int32)
    y0 = np.floor(ty).astype(np.int32)
    fx, fy = tx - x0, ty - y0
    x1, y1 = (x0 + 1) % tw, (y0 + 1) % th
    x0 %= tw
    y0 %= th
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bottom = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def soft_ellipse(height: int, width: int, cx: float, cy: float, rx: float, ry: float, blur_px: float) -> Array:
    """A blurred ellipse mask (0..1), e.g. for shadows."""
    x, y = grid_xy(height, width)
    inside = ((((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) <= 1.0).astype(np.float32)
    return blur_mask(inside, blur_px)


def supersampled(layer_rgb: Array, layer_alpha: Array, ss: int) -> tuple[Array, Array]:
    """Downsample a premultiplied float layer drawn ``ss`` times larger (LANCZOS)."""
    h, w = layer_alpha.shape[0] // ss, layer_alpha.shape[1] // ss
    inv = 1.0 / np.maximum(layer_alpha, 1e-6)
    rgba = np.dstack([to_uint8(layer_rgb * inv[..., None]), to_uint8(layer_alpha)])
    small = Image.fromarray(rgba, "RGBA").resize((w, h), Image.Resampling.LANCZOS)
    arr = from_uint8(small)
    return arr[..., :3] * arr[..., 3:4], arr[..., 3]


def paste_layer(base: Array, layer_rgb: Array, layer_alpha: Array, x0: int, y0: int) -> None:
    """Composite a premultiplied layer onto ``base`` (in place) at (x0, y0)."""
    h, w = layer_alpha.shape
    region = base[y0 : y0 + h, x0 : x0 + w]
    region[:] = layer_rgb + region * (1.0 - layer_alpha[..., None])


def depth_of_field(rgb: Array, amount: Array, radii: Sequence[float]) -> Array:
    """Blend between progressively blurred copies; ``amount`` 0 = sharp .. len(radii) = most blurred."""
    levels = [rgb] + [blur(rgb, r) for r in radii]
    amount = np.clip(amount, 0.0, float(len(radii)))
    out = np.zeros_like(rgb)
    for i, level in enumerate(levels):
        weight = np.clip(1.0 - np.abs(amount - i), 0.0, 1.0)
        out += level * weight[..., None]
    return out


def camera_finish(rgb: Array, rng: np.random.Generator, *, soften: float = 0.6, grain: float = 0.014,
                  chroma: float = 0.006, vignette: float = 0.28, warmth: float = 0.02) -> Image.Image:
    """Lens softness, vignette, a gentle colour grade and sensor noise (stronger in shadows)."""
    h, w = rgb.shape[:2]
    rgb = blur(rgb, soften)
    x, y = grid_xy(h, w)
    r2 = ((x - w / 2) / (w / 2)) ** 2 * 0.55 + ((y - h / 2) / (h / 2)) ** 2 * 0.45
    rgb = rgb * (1.0 - vignette * r2 ** 1.3)[..., None]
    rgb = rgb * np.array([1.0 + warmth, 1.0, 1.0 - warmth], np.float32)
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    strength = (1.25 - 0.6 * np.clip(lum, 0, 1))[..., None]
    noise = rng.standard_normal((h, w, 1), dtype=np.float32) * grain
    noise = noise + rng.standard_normal((h, w, 3), dtype=np.float32) * chroma
    return Image.fromarray(to_uint8(rgb + noise * strength))


# =============================================================================
# 03 - a glazed ceramic mug standing on a wooden table (photo)
# =============================================================================

def wood_table(x: Array, y: Array, horizon: float, rng: np.random.Generator, base: str = "#CDAE88") -> Array:
    """Light oak seen in perspective: the grain runs away from the camera toward the vanishing point."""
    depth = 1.0 / np.maximum(y - horizon, 1.0)
    u = (x - x.shape[-1] / 2.0) * depth          # across the table, 0 at the picture's centre
    v = depth * 900.0                            # away from the camera
    streak_tex = fbm(256, 256, 16.0, rng, octaves=4)
    broad_tex = fbm(128, 128, 20.0, rng, octaves=3)
    fine_tex = value_noise(256, 256, 3.0, rng)
    # Sampling noise stretched along the depth axis gives long, uneven grain streaks.
    streaks = sample_tex(streak_tex, u * 420.0, v * 2.2)
    broad = sample_tex(broad_tex, u * 30.0, v * 0.9)
    pores = sample_tex(fine_tex, u * 900.0, v * 30.0)
    tone = 1.0 + 0.045 * broad + 0.05 * streaks - 0.03 * smoothstep(0.35, 0.8, streaks) + 0.012 * pores
    col = hexrgb(base) * tone[..., None]
    # Plank seams every few units across, faint.
    seam = np.abs(((u * 2.6 + 0.37) % 1.0) - 0.5)
    col *= (1.0 - 0.13 * smoothstep(0.495 - 0.0018 / np.maximum(depth * 260.0, 1e-3), 0.5, seam))[..., None]
    return col


def mug_layer(ss: int, rng: np.random.Generator, *, cx: float, base_y: float,
              radius: float, height_px: float, glaze: str, rim: str, clay: str, coffee: str,
              light: tuple[float, float, float]) -> tuple[Array, Array, Box]:
    """A shaded mug drawn into its own supersampled layer; returns (premult rgb, alpha, box)."""
    R, top_y = radius, base_y - height_px
    ry_top, ry_bot = 0.27 * R, 0.31 * R
    handle_ax, handle_by = 0.46 * R, 0.66 * R
    box = (cx - R - 8, top_y - ry_top - 8, cx + R + handle_ax * 2.0 + 10, base_y + ry_bot + 8)
    bx0, by0 = int(box[0]), int(box[1])
    bw, bh = int(math.ceil(box[2] - bx0)), int(math.ceil(box[3] - by0))
    x = (np.arange(bw * ss, dtype=np.float32) + 0.5) / ss + bx0
    y = (np.arange(bh * ss, dtype=np.float32) + 0.5) / ss + by0
    x, y = x[None, :], y[:, None]
    lx, ly, lz = light
    hx, hy, hz = unit(np.float32(lx), np.float32(ly), np.float32(lz + 1.0))
    aa = 1.0 / ss

    rgb = np.zeros((bh * ss, bw * ss, 3), np.float32)
    alpha = np.zeros((bh * ss, bw * ss), np.float32)

    def put(cover: Array, color: Array) -> None:
        cover3 = cover[..., None]
        rgb[:] = color * cover3 + rgb * (1.0 - cover3)
        alpha[:] = cover + alpha * (1.0 - cover)

    glaze_c, rim_c, clay_c = hexrgb(glaze), hexrgb(rim), hexrgb(clay)
    specks = value_noise(bh * ss, bw * ss, 1.6 * ss, rng)
    speck = smoothstep(1.05, 1.35, specks)  # sparse dark iron specks in the glaze
    mottle = fbm(bh * ss, bw * ss, 26.0 * ss, rng, octaves=3)

    def ceramic(nx: Array, ny: Array, nz: Array, albedo: Array, gloss: float = 1.0) -> Array:
        ndl = nx * lx + ny * ly + nz * lz
        diffuse = np.clip((ndl + 0.25) / 1.25, 0.0, 1.0)
        ndh = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
        spec = gloss * (0.85 * ndh ** 90 + 0.10 * ndh ** 12)
        # The window to the left, reflected in the glaze: a soft vertical band.
        refl_x = 2.0 * nz * nx
        window = gloss * 0.34 * smoothstep(-1.0, -0.86, refl_x) * (1.0 - smoothstep(-0.7, -0.42, refl_x))
        # A crisp highlight line, as glossy glaze shows under a window.
        spec = spec + gloss * 0.55 * np.exp(-(((nx + 0.36) / 0.05) ** 2)) * np.clip(nz * 1.4 - 0.2, 0.0, 1.0)
        # Grazing angles mirror the room: dim on the far (right) side.
        fresnel = (1.0 - np.clip(nz, 0.0, 1.0)) ** 3
        window = window - gloss * 0.25 * fresnel * smoothstep(-0.2, 0.6, nx)
        bounce = 0.10 * np.clip(ny, 0.0, 1.0)  # warm light bouncing up from the table
        shade = 0.30 + 0.78 * diffuse
        col = albedo * shade[..., None] + (spec + window)[..., None] * np.array([1.0, 0.98, 0.95], np.float32)
        return col + bounce[..., None] * np.array([0.30, 0.22, 0.12], np.float32)

    dx = x - cx
    s = np.sqrt(np.clip(1.0 - (dx / R) ** 2, 0.0, 1.0))

    # Handle (behind the body where they meet).
    hcx, hcy = cx + R - 0.06 * R, top_y + 0.42 * height_px
    ko = np.sqrt(((x - hcx) / handle_ax) ** 2 + ((y - hcy) / handle_by) ** 2)
    ki = np.sqrt(((x - hcx - 0.05 * R) / (handle_ax * 0.58)) ** 2 + ((y - hcy) / (handle_by * 0.66)) ** 2)
    d_out = (1.0 - ko) * min(handle_ax, handle_by)
    d_in = (ki - 1.0) * min(handle_ax * 0.58, handle_by * 0.66)
    handle_cover = np.clip(np.minimum(d_out, d_in) / aa + 0.5, 0.0, 1.0) * (x > cx + R * 0.7)
    t = np.clip(d_out / np.maximum(d_out + d_in, 1e-3), 0.0, 1.0)
    across = 2.0 * t - 1.0          # -1 outer edge .. +1 inner edge
    rx_dir, ry_dir, _ = unit(x - hcx, (y - hcy) * (handle_ax / handle_by) ** 2, np.zeros_like(x))
    nz_h = np.sqrt(np.clip(1.0 - across ** 2, 0.0, 1.0))
    h_col = ceramic(-across * rx_dir, -across * ry_dir, nz_h, glaze_c * (1.0 + 0.05 * mottle)[..., None])
    put(handle_cover, h_col * (1.0 - 0.55 * speck)[..., None])

    # Body side.
    top_edge = top_y - ry_top * s
    bottom_edge = base_y + ry_bot * s
    side_dist = np.minimum(np.minimum(R - np.abs(dx), y - top_edge), bottom_edge - y)
    body_cover = np.clip(side_dist / aa + 0.5, 0.0, 1.0)
    nx, ny, nz = unit(dx / R, 0.28 * s, 0.96 * s)
    albedo = glaze_c * (1.0 + 0.06 * mottle)[..., None]
    foot = smoothstep(-0.8, 0.8, y - (bottom_edge - 0.10 * R - 1.4 * np.sin(dx * 0.031) - 0.7 * np.sin(dx * 0.11)))
    col = ceramic(nx, ny, nz, albedo) * (1.0 - foot)[..., None] + ceramic(nx, ny, nz, clay_c, gloss=0.08) * foot[..., None]
    col *= (1.0 - 0.55 * speck * (1.0 - foot))[..., None]
    col *= (1.0 - 0.22 * smoothstep(bottom_edge - 0.25 * R, bottom_edge, y))[..., None]
    put(body_cover, col)

    # Rim, inner wall and coffee inside the top ellipse.
    wall = 0.075 * R
    ri, ryi = R - wall, ry_top * (R - wall) / R
    ko_top = np.sqrt((dx / R) ** 2 + ((y - top_y) / ry_top) ** 2)
    ki_top = np.sqrt((dx / ri) ** 2 + ((y - top_y) / ryi) ** 2)
    opening_cover = np.clip((1.0 - ko_top) * ry_top / aa + 0.5, 0.0, 1.0)
    rim_col = ceramic(np.zeros_like(dx), np.full_like(dx, -0.92), np.full_like(dx, 0.39), mix(glaze_c, rim_c, 0.75))
    put(opening_cover, rim_col)
    inner_cover = np.clip((1.0 - ki_top) * ryi / aa + 0.5, 0.0, 1.0)
    si = np.sqrt(np.clip(1.0 - (dx / ri) ** 2, 0.0, 1.0))
    inx, iny, inz = unit(-dx / ri, 0.28 * si, 0.96 * si)
    inner = ceramic(inx, iny, inz, glaze_c * 0.85, gloss=0.5) * 0.62
    # The rim shades the left part of the inside from the window light.
    inner *= (0.55 + 0.45 * smoothstep(-0.6 * ri, 0.5 * ri, dx))[..., None]
    put(inner_cover, inner)
    coffee_y = top_y + 0.36 * R
    kc = np.sqrt((dx / ri) ** 2 + ((y - coffee_y) / ryi) ** 2)
    coffee_cover = np.clip((1.0 - kc) * ryi / aa + 0.5, 0.0, 1.0) * inner_cover
    cof = hexrgb(coffee) * (0.75 + 0.35 * smoothstep(-0.8 * ri, 0.7 * ri, dx))[..., None]
    meniscus = smoothstep(0.86, 0.99, kc)
    cof = mix(cof, hexrgb(coffee) * 1.9, meniscus * 0.5)
    glint = np.exp(-(((dx + 0.35 * ri) / (0.22 * ri)) ** 2 + ((y - coffee_y + 0.15 * ryi) / (0.18 * ryi)) ** 2))
    cof = cof + (0.35 * glint)[..., None]
    put(coffee_cover, cof)
    # A thin specular line along the front of the rim, where it faces the light.
    rim_line = np.exp(-(((ko_top - 0.965) / 0.018) ** 2)) * (y > top_y) * smoothstep(0.2 * R, -0.7 * R, dx)
    rgb += (0.45 * rim_line * alpha)[..., None]

    small_rgb, small_alpha = supersampled(rgb, alpha, ss)
    return small_rgb, small_alpha, (bx0, by0, bx0 + bw, by0 + bh)


def make_03(out: Path) -> None:
    w, h = 1600, 1200
    rng = np.random.default_rng(303)
    x, y = grid_xy(h, w)
    horizon, table_back = 150.0, 520.0
    light = light_dir(-0.72, -0.48, 0.55)

    window_glow = np.exp(-(((x - 120.0) / 1000.0) ** 2 + ((y - 120.0) / 760.0) ** 2))
    wall = hexrgb("#D8CEC1") * (0.62 + 0.48 * window_glow)[..., None]
    wall *= (1.0 + 0.016 * fbm(h, w, 90.0, rng) + 0.006 * value_noise(h, w, 2.0, rng))[..., None]
    wall *= (1.0 - 0.20 * smoothstep(table_back - 80.0, table_back, y) ** 2)[..., None]

    table = wood_table(x, y, horizon, rng)
    table_light = 0.70 + 0.42 * np.exp(-(((x - 150.0) / 1150.0) ** 2 + ((y - 520.0) / 1000.0) ** 2))
    table *= table_light[..., None]
    table_cover = smoothstep(table_back - 0.6, table_back + 0.6, y)
    scene = mix(wall, table, table_cover)
    # A faint highlight on the table's back edge.
    scene += (0.05 * np.exp(-(((y - table_back - 2.5) / 2.0) ** 2)))[..., None]

    cx, base_y, radius = 760.0, 905.0, 172.0
    shadow = 0.34 * soft_ellipse(h, w, cx + 250.0, base_y - 12.0, 320.0, 58.0, 30.0)
    shadow = np.maximum(shadow, 0.30 * soft_ellipse(h, w, cx + 20.0, base_y + 6.0, radius * 1.25, radius * 0.48, 22.0))
    shadow = np.maximum(shadow, 0.62 * soft_ellipse(h, w, cx + 4.0, base_y + 3.0, radius * 1.0, radius * 0.32, 6.0))
    scene *= (1.0 - shadow * table_cover)[..., None]

    # Background is out of focus, the table sharpens toward the mug's distance.
    mug_depth = 1.0 / (base_y - horizon)
    depth = 1.0 / np.maximum(y - horizon, 1.0)
    focus_gap = np.abs(depth - mug_depth) / mug_depth
    blur_amount = np.where(y < table_back, 2.0, np.clip(focus_gap * 2.4, 0.0, 2.0))
    scene = depth_of_field(scene, np.broadcast_to(blur_amount, (h, w)), (1.6, 4.0))

    layer_rgb, layer_alpha, (bx0, by0, _, _) = mug_layer(
        3, rng, cx=cx, base_y=base_y, radius=radius, height_px=360.0,
        glaze="#2F6E8E", rim="#EADFCF", clay="#C9A585", coffee="#3A2316", light=light,
    )
    paste_layer(scene, layer_rgb, layer_alpha, bx0, by0)
    camera_finish(scene, rng, soften=0.55, grain=0.012, chroma=0.005).save(out / "03_object_on_table.jpg", quality=88)


# =============================================================================
# Soft toys from ellipsoids (04, 05): z-buffered parts, fuzzy fur, felt decals
# =============================================================================

@dataclass(frozen=True)
class Part:
    """One stuffed ellipsoid of a plush toy, in output pixels (z points at the camera)."""
    cx: float
    cy: float
    cz: float
    rx: float
    ry: float
    rz: float
    color: str
    angle: float = 0.0     # rotation in the picture plane, degrees clockwise
    fur: float = 1.0       # 0 = smooth (buttons, nose)
    gloss: float = 0.0


@dataclass(frozen=True)
class Decal:
    """A coloured patch (felt, embroidery) on one part, given as a 2-D shape."""
    part: int
    shape: Shape
    color: str


def render_toy(parts: Sequence[Part], decals: Sequence[Decal], ss: int, rng: np.random.Generator,
               light: tuple[float, float, float], *, fur_px: float = 2.4,
               margin: int = 10) -> tuple[Array, Array, tuple[int, int]]:
    """Render a plush toy into its own layer; returns (premultiplied rgb, alpha, top-left)."""
    reach = [max(p.rx, p.ry) + fur_px * 2 for p in parts]
    x0 = int(math.floor(min(p.cx - r for p, r in zip(parts, reach)))) - margin
    y0 = int(math.floor(min(p.cy - r for p, r in zip(parts, reach)))) - margin
    x1 = int(math.ceil(max(p.cx + r for p, r in zip(parts, reach)))) + margin
    y1 = int(math.ceil(max(p.cy + r for p, r in zip(parts, reach)))) + margin
    W, H = (x1 - x0) * ss, (y1 - y0) * ss
    X = ((np.arange(W, dtype=np.float32) + 0.5) / ss + x0)[None, :]
    Y = ((np.arange(H, dtype=np.float32) + 0.5) / ss + y0)[:, None]

    fine = value_noise(H, W, 1.0 * ss, rng)
    clump = value_noise(H, W, 5.0 * ss, rng)
    fuzz = (0.7 * fine + 0.45 * clump) * fur_px
    far = np.float32(-1e9)
    best_z = np.full((H, W), far, np.float32)
    second_z = np.full((H, W), far, np.float32)
    best_i = np.full((H, W), -1, np.int16)
    nx = np.zeros((H, W), np.float32)
    ny = np.zeros((H, W), np.float32)
    nz = np.ones((H, W), np.float32)

    for i, p in enumerate(parts):
        r = max(p.rx, p.ry) + fur_px * 2
        wx0 = max(0, int((p.cx - r - x0) * ss))
        wx1 = min(W, int(math.ceil((p.cx + r - x0) * ss)))
        wy0 = max(0, int((p.cy - r - y0) * ss))
        wy1 = min(H, int(math.ceil((p.cy + r - y0) * ss)))
        win = (slice(wy0, wy1), slice(wx0, wx1))
        a = math.radians(p.angle)
        ca, sa = math.cos(a), math.sin(a)
        dx, dy = X[:, wx0:wx1] - p.cx, Y[wy0:wy1] - p.cy
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        k2 = (u / p.rx) ** 2 + (v / p.ry) ** 2
        depth = np.sqrt(np.clip(1.0 - k2, 0.0, 1.0))
        z = p.cz + p.rz * depth
        inside_px = (1.0 - np.sqrt(k2)) * min(p.rx, p.ry)
        inside = inside_px + fuzz[win] * p.fur > 0.0
        z = np.where(inside, z, far).astype(np.float32)
        bz, sz = best_z[win], second_z[win]
        better = z > bz
        sz[:] = np.where(better, bz, np.maximum(sz, z))
        bz[:] = np.where(better, z, bz)
        best_i[win] = np.where(better, i, best_i[win])
        lu, lv, lw = u / p.rx ** 2, v / p.ry ** 2, depth / p.rz
        gx, gy, gz = unit(lu * ca - lv * sa, lu * sa + lv * ca, lw)
        nx[win] = np.where(better, gx, nx[win])
        ny[win] = np.where(better, gy, ny[win])
        nz[win] = np.where(better, gz, nz[win])

    # Which colour each pixel gets: a part's own colour, or a decal painted on it.
    colors = np.stack([hexrgb(p.color) for p in parts] + [hexrgb(d.color) for d in decals])
    paint = best_i.copy()
    for k, d in enumerate(decals):
        bx0, by0, bx1, by1 = _box_grow(d.shape.box, fur_px * 2)
        wx0, wx1 = max(0, int((bx0 - x0) * ss)), min(W, int(math.ceil((bx1 - x0) * ss)))
        wy0, wy1 = max(0, int((by0 - y0) * ss)), min(H, int(math.ceil((by1 - y0) * ss)))
        if wx0 >= wx1 or wy0 >= wy1:
            continue
        win = (slice(wy0, wy1), slice(wx0, wx1))
        on = (best_i[win] == d.part) & (d.shape.sdf(X[:, wx0:wx1], Y[wy0:wy1]) + 0.35 * fuzz[win] < 0.0)
        paint[win][on] = len(parts) + k
    fur_lut = np.array([p.fur for p in parts], np.float32)
    gloss_lut = np.array([p.gloss for p in parts], np.float32)
    grad_y, grad_x = np.gradient(fine * 0.9 + clump * 0.4)
    lx, ly, lz = light
    hx, hy, hz = unit(np.float32(lx), np.float32(ly), np.float32(lz + 1.0))

    # Shade a band of rows at a time so very large renders stay light on memory.
    out = np.zeros((H, W, 4), np.uint8)
    band = 256 * ss
    for top in range(0, H, band):
        rows = slice(top, min(H, top + band))
        index = np.maximum(best_i[rows], 0)
        furs, glosses = fur_lut[index], gloss_lut[index]
        bump = 0.55 * ss * furs
        bnx, bny, bnz = unit(nx[rows] - grad_x[rows] * bump, ny[rows] - grad_y[rows] * bump, nz[rows])
        albedo = colors[np.maximum(paint[rows], 0)]
        albedo *= (1.0 + furs * (0.08 * fine[rows] + 0.05 * clump[rows]))[..., None]
        diffuse = np.clip((bnx * lx + bny * ly + bnz * lz + 0.45) / 1.45, 0.0, 1.0)
        crease = np.clip(1.0 - (best_z[rows] - second_z[rows]) / 22.0, 0.0, 1.0) * (second_z[rows] > far / 2)
        sheen = furs * 0.16 * (1.0 - np.clip(bnz, 0.0, 1.0)) ** 2
        ndh = np.clip(bnx * hx + bny * hy + bnz * hz, 0.0, 1.0)
        spec = glosses * (0.9 * ndh ** 70 + 0.12 * ndh ** 8)
        shade = (0.30 + 0.80 * diffuse) * (1.0 - 0.38 * crease)
        rgb = albedo * shade[..., None] + (sheen + spec)[..., None]
        out[rows, :, :3] = to_uint8(rgb)
        out[rows, :, 3] = np.where(best_i[rows] >= 0, 255, 0)
    del best_z, second_z, nx, ny, nz, grad_x, grad_y, fine, clump, fuzz, paint
    small = Image.fromarray(out, "RGBA").resize((W // ss, H // ss), Image.Resampling.LANCZOS)
    arr = from_uint8(small)
    small_rgb, small_alpha = arr[..., :3] * arr[..., 3:4], arr[..., 3]
    return small_rgb, small_alpha, (x0, y0)


def plush_bear(cx: float, bottom: float, scale: float = 1.0) -> tuple[list[Part], list[Decal]]:
    """A sitting teddy-style bear with a ribbon bow (original design), feet resting on ``bottom``."""
    fur, light_fur, pad, ink, bow = "#C98F58", "#F1DDBF", "#EBCFA6", "#2B1D17", "#C23A48"

    def P(x: float, y: float) -> tuple[float, float]:
        return cx + x * scale, bottom + y * scale

    def S(v: float) -> float:
        return v * scale

    parts = [
        Part(*P(0, -215), S(0), S(178), S(200), S(150), fur),                       # 0 body
        Part(*P(0, -490), S(70), S(160), S(140), S(135), fur),                      # 1 head
        Part(*P(-128, -608), S(10), S(56), S(54), S(30), fur),                      # 2 ear L
        Part(*P(128, -608), S(10), S(56), S(54), S(30), fur),                       # 3 ear R
        Part(*P(0, -432), S(178), S(76), S(56), S(48), light_fur),                  # 4 muzzle
        Part(*P(0, -458), S(222), S(23), S(16), S(11), ink, fur=0.0, gloss=0.6),     # 5 nose
        Part(*P(-62, -512), S(193), S(15), S(17), S(9), ink, fur=0.0, gloss=1.0),    # 6 eye L
        Part(*P(62, -512), S(193), S(15), S(17), S(9), ink, fur=0.0, gloss=1.0),     # 7 eye R
        Part(*P(-160, -250), S(48), S(58), S(118), S(62), fur, angle=24),            # 8 arm L
        Part(*P(160, -250), S(48), S(58), S(118), S(62), fur, angle=-24),            # 9 arm R
        Part(*P(-98, -62), S(110), S(82), S(64), S(96), fur),                       # 10 leg L
        Part(*P(98, -62), S(110), S(82), S(64), S(96), fur),                        # 11 leg R
        Part(*P(-105, -58), S(196), S(50), S(42), S(14), pad),                      # 12 sole L
        Part(*P(105, -58), S(196), S(50), S(42), S(14), pad),                       # 13 sole R
        Part(*P(-50, -352), S(150), S(46), S(26), S(22), bow, fur=0.3, angle=-12),   # 14 bow L
        Part(*P(50, -352), S(150), S(46), S(26), S(22), bow, fur=0.3, angle=12),     # 15 bow R
        Part(*P(0, -350), S(166), S(18), S(16), S(14), bow, fur=0.3),                # 16 knot
    ]
    decals = [
        Decal(0, ellipse(*P(0, -190), S(112), S(122)), light_fur),
        Decal(2, ellipse(*P(-126, -604), S(30), S(29)), pad),
        Decal(3, ellipse(*P(126, -604), S(30), S(29)), pad),
        Decal(4, polyline([P(0, -446), P(0, -420)], S(5)), ink),
        Decal(4, polyline(bezier(P(-30, -414), P(-14, -400), P(0, -418)), S(5)), ink),
        Decal(4, polyline(bezier(P(0, -418), P(14, -400), P(30, -414)), S(5)), ink),
    ]
    # Glints in the button eyes.
    for ex in (-62, 62):
        decals.append(Decal(6 if ex < 0 else 7, circle(*P(ex - 5, -518), S(4.5)), "#F4F1EC"))
    return parts, decals


def bokeh(rgb: Array, cx: float, cy: float, radius: float, color: Array, strength: float) -> None:
    """Add one out-of-focus light disc (slightly brighter at the rim, like real lenses)."""
    h, w = rgb.shape[:2]
    x0, x1 = max(0, int(cx - radius - 3)), min(w, int(cx + radius + 4))
    y0, y1 = max(0, int(cy - radius - 3)), min(h, int(cy + radius + 4))
    if x0 >= x1 or y0 >= y1:
        return
    x, y = grid_xy(y1 - y0, x1 - x0, (x0, y0, 0, 0))
    dist = np.hypot(x - cx, y - cy)
    disc = smoothstep(radius + 1.5, radius - 1.5, dist) * (0.78 + 0.22 * smoothstep(radius * 0.55, radius, dist))
    rgb[y0:y1, x0:x1] += (disc * strength)[..., None] * color


SHELF_COLORS = (
    "#E4572E", "#F3A712", "#29335C", "#669BBC", "#A8C686", "#DB2B39", "#F0C987", "#7D5BA6",
    "#2A9D8F", "#E9C46A", "#F4A261", "#264653", "#E76F51", "#8AB17D", "#B56576", "#6D597A",
    "#355070", "#EAAC8B", "#FFD166", "#06D6A0", "#118AB2", "#EF476F", "#F7F7F2", "#3D405B",
)


def draw_shelf_items(d: ImageDraw.ImageDraw, rng: np.random.Generator, shelf_y: int, x_start: int,
                     x_end: int, max_h: int) -> None:
    """Fill one shelf with books, jars, plants, boxes and toys."""
    def pick() -> str:
        return SHELF_COLORS[int(rng.integers(len(SHELF_COLORS)))]

    x = x_start
    while x < x_end:
        kind = rng.choice(["books", "books", "jar", "plant", "box", "ball", "frame"])
        if kind == "books":
            for _ in range(int(rng.integers(3, 9))):
                bw, bh = int(rng.integers(16, 44)), int(rng.integers(int(max_h * 0.55), max_h))
                col = pick()
                d.rectangle([x, shelf_y - bh, x + bw, shelf_y], fill=col)
                for band in rng.integers(10, bh - 10, size=2):
                    d.rectangle([x + 2, shelf_y - band, x + bw - 2, shelf_y - band + 6], fill=pick())
                x += bw + 1
        elif kind == "jar":
            jw, jh = int(rng.integers(60, 96)), int(rng.integers(80, min(140, max_h)))
            d.rounded_rectangle([x, shelf_y - jh, x + jw, shelf_y], radius=14, fill=pick())
            d.rectangle([x + 6, shelf_y - jh - 14, x + jw - 6, shelf_y - jh + 4], fill="#B8B2A7")
            d.rectangle([x + 12, shelf_y - jh + 18, x + 20, shelf_y - 12], fill="#FFFFFF")
            x += jw + 10
        elif kind == "plant":
            pw = int(rng.integers(70, 110))
            d.polygon([(x, shelf_y - 70), (x + pw, shelf_y - 70), (x + pw - 12, shelf_y), (x + 12, shelf_y)], fill="#C8693F")
            for _ in range(26):
                lx = x + pw / 2 + rng.normal(0, pw * 0.45)
                ly = shelf_y - 70 - abs(rng.normal(0, max_h * 0.35))
                r = rng.integers(10, 24)
                green = ("#3E7C3A", "#5FA052", "#88C070", "#2F5E2E")[int(rng.integers(4))]
                d.ellipse([lx - r, ly - r * 0.6, lx + r, ly + r * 0.6], fill=green)
            x += pw + 16
        elif kind == "box":
            bw, bh = int(rng.integers(80, 150)), int(rng.integers(50, min(120, max_h)))
            col, stripe = pick(), pick()
            d.rectangle([x, shelf_y - bh, x + bw, shelf_y], fill=col)
            for sx in range(x + 8, x + bw - 8, 22):
                d.rectangle([sx, shelf_y - bh + 6, sx + 8, shelf_y - 6], fill=stripe)
            x += bw + 8
        elif kind == "ball":
            r = int(rng.integers(26, 48))
            d.ellipse([x, shelf_y - 2 * r, x + 2 * r, shelf_y], fill=pick())
            d.ellipse([x + r * 0.4, shelf_y - 1.6 * r, x + r * 0.9, shelf_y - 1.2 * r], fill="#FFFFFF")
            x += 2 * r + 10
        else:
            fw, fh = int(rng.integers(90, 150)), int(rng.integers(90, min(160, max_h)))
            d.rectangle([x, shelf_y - fh, x + fw, shelf_y], fill="#2D2A32")
            inner = [x + 8, shelf_y - fh + 8, x + fw - 8, shelf_y - 8]
            d.rectangle(inner, fill=pick())
            d.ellipse([inner[0] + 10, inner[1] + 10, inner[0] + 50, inner[1] + 50], fill=pick())
            d.polygon([(inner[0], inner[3]), (inner[0] + fw * 0.4, inner[1] + fh * 0.4), (inner[2], inner[3])], fill=pick())
            x += fw + 12


def busy_room(w: int, h: int, table_back: int, rng: np.random.Generator) -> tuple[Array, list[tuple[float, float, float, Array, float]]]:
    """A cluttered bookcase wall (sharp, before blurring) and the lights that become bokeh."""
    img = Image.new("RGB", (w, h), "#D9CBB0")
    d = ImageDraw.Draw(img)
    for x in range(-20, w, 52):               # striped wallpaper
        d.rectangle([x, 0, x + 24, h], fill="#C9B994")
    for y in range(12, h, 40):
        for x in range(12 + (y // 40 % 2) * 26, w, 52):
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill="#B5543F")
    wood, wood_edge = "#7A4E2D", "#9C6A43"
    d.rectangle([0, 0, 34, table_back], fill=wood)
    d.rectangle([w - 34, 0, w, table_back], fill=wood)
    shelves = [(250, 230), (500, 230), (table_back + 30, 210)]
    for shelf_y, max_h in shelves:
        draw_shelf_items(d, rng, shelf_y, 40 + int(rng.integers(0, 30)), w - 60, max_h)
        d.rectangle([0, shelf_y, w, shelf_y + 22], fill=wood)
        d.rectangle([0, shelf_y, w, shelf_y + 5], fill=wood_edge)
    lights = []
    for i in range(16):                        # a sagging string of fairy lights
        t = i / 15
        lx = 30 + t * (w - 60)
        ly = 70 + 120 * 4 * t * (1 - t) + rng.normal(0, 6)
        d.line([(lx - 50, ly - 6), (lx + 50, ly - 6)], fill="#3A3A3A", width=3)
        warm = np.array([1.0, 0.78 + rng.uniform(-0.08, 0.08), 0.42 + rng.uniform(-0.1, 0.1)], np.float32)
        lights.append((lx, ly, float(rng.uniform(20, 34)), warm, float(rng.uniform(0.35, 0.6))))
    for _ in range(10):                        # reflections on glass and gloss
        lx, ly = rng.uniform(60, w - 60), rng.uniform(150, table_back - 30)
        tint = hexrgb(SHELF_COLORS[int(rng.integers(len(SHELF_COLORS)))]) * 0.5 + 0.5
        lights.append((float(lx), float(ly), float(rng.uniform(12, 24)), tint, float(rng.uniform(0.12, 0.3))))
    room = from_uint8(img)
    x, y = grid_xy(h, w)
    lamp = np.exp(-(((x - w * 0.82) / 520.0) ** 2 + ((y - 160.0) / 420.0) ** 2))
    room = room * (0.62 + 0.5 * lamp)[..., None] + (0.10 * lamp)[..., None] * np.array([1.0, 0.8, 0.5], np.float32)
    return room, lights


def make_04(out: Path) -> None:
    w, h = 1600, 1200
    rng = np.random.default_rng(404)
    table_back, horizon = 720, 330.0
    room, lights = busy_room(w, h, table_back, rng)
    room = blur(room, 9.0)
    for lx, ly, radius, color, strength in lights:
        bokeh(room, lx, ly, radius, color, strength)

    x, y = grid_xy(h, w)
    table = wood_table(x, y, horizon, rng, base="#8E6243")
    table *= (0.72 + 0.4 * np.exp(-(((x - 500.0) / 1100.0) ** 2 + ((y - 760.0) / 700.0) ** 2)))[..., None]
    table_cover = smoothstep(table_back - 0.6, table_back + 0.6, y)
    cx, bottom = 790.0, 1030.0
    shadow = 0.45 * soft_ellipse(h, w, cx + 30.0, bottom - 15.0, 270.0, 48.0, 18.0)
    shadow = np.maximum(shadow, 0.25 * soft_ellipse(h, w, cx + 80.0, bottom - 40.0, 360.0, 90.0, 40.0))
    table *= (1.0 - shadow)[..., None]
    toy_depth = 1.0 / (bottom - horizon)
    depth = 1.0 / np.maximum(y - horizon, 1.0)
    table_blur = np.clip(np.abs(depth - toy_depth) / toy_depth * 3.0, 0.0, 2.0)
    table = depth_of_field(table, np.broadcast_to(table_blur, (h, w)), (2.0, 5.0))
    scene = mix(room, table, table_cover)
    # The table's front edge region also catches a little room light.
    scene += (0.04 * np.exp(-(((y - table_back - 3.0) / 3.0) ** 2)))[..., None]

    parts, decals = plush_bear(cx, bottom, scale=1.0)
    layer_rgb, layer_alpha, (bx0, by0) = render_toy(parts, decals, 3, rng, light_dir(-0.55, -0.62, 0.56))
    paste_layer(scene, layer_rgb, layer_alpha, bx0, by0)
    camera_finish(scene, rng, soften=0.6, grain=0.022, chroma=0.010, vignette=0.32).save(out / "04_busy_photo.jpg", quality=86)


# =============================================================================
# 05 - a very large studio photo of a plush bunny (6400 x 4800)
# =============================================================================

def plush_bunny(cx: float, bottom: float, scale: float = 1.0) -> tuple[list[Part], list[Decal]]:
    """A sitting lilac bunny with long ears (original design), feet resting on ``bottom``."""
    fur, cream, pink, ink = "#B7A1DA", "#F4EEF6", "#EE9DB8", "#2A2233"

    def P(x: float, y: float) -> tuple[float, float]:
        return cx + x * scale, bottom + y * scale

    def S(v: float) -> float:
        return v * scale

    parts = [
        Part(*P(0, -228), S(0), S(186), S(212), S(160), fur),                       # 0 body
        Part(*P(0, -520), S(60), S(170), S(146), S(145), fur),                      # 1 head
        Part(*P(-80, -800), S(20), S(50), S(168), S(34), fur, angle=-9),            # 2 ear L
        Part(*P(84, -796), S(20), S(50), S(168), S(34), fur, angle=11),             # 3 ear R
        Part(*P(0, -462), S(170), S(72), S(48), S(42), cream),                      # 4 muzzle
        Part(*P(0, -490), S(210), S(18), S(12), S(9), pink, fur=0.0, gloss=0.5),     # 5 nose
        Part(*P(-64, -548), S(186), S(15), S(18), S(9), ink, fur=0.0, gloss=1.0),    # 6 eye L
        Part(*P(64, -548), S(186), S(15), S(18), S(9), ink, fur=0.0, gloss=1.0),     # 7 eye R
        Part(*P(-152, -268), S(46), S(54), S(106), S(60), fur, angle=20),            # 8 arm L
        Part(*P(152, -268), S(46), S(54), S(106), S(60), fur, angle=-20),            # 9 arm R
        Part(*P(-102, -64), S(108), S(88), S(64), S(108), fur),                     # 10 foot L
        Part(*P(102, -64), S(108), S(88), S(64), S(108), fur),                      # 11 foot R
        Part(*P(-106, -60), S(206), S(52), S(40), S(14), cream),                    # 12 sole L
        Part(*P(106, -60), S(206), S(52), S(40), S(14), cream),                     # 13 sole R
    ]
    decals = [
        Decal(0, ellipse(*P(0, -205), S(108), S(124)), cream),
        Decal(2, ellipse(*P(-80, -790), S(24), S(126), -9), pink),
        Decal(3, ellipse(*P(84, -786), S(24), S(126), 11), pink),
        Decal(1, ellipse(*P(-112, -478), S(26), S(15)), "#E9A9C8"),
        Decal(1, ellipse(*P(112, -478), S(26), S(15)), "#E9A9C8"),
        Decal(4, polyline([P(0, -478), P(0, -456)], S(4.5)), ink),
        Decal(4, polyline(bezier(P(-24, -450), P(-12, -438), P(0, -454)), S(4.5)), ink),
        Decal(4, polyline(bezier(P(0, -454), P(12, -438), P(24, -450)), S(4.5)), ink),
    ]
    for i, ex in ((6, -64), (7, 64)):
        decals.append(Decal(i, circle(*P(ex - 5, -554), S(4.5)), "#F6F3F8"))
    return parts, decals


def make_05(out: Path) -> None:
    full_w, full_h = 6400, 4800
    w, h = full_w // 2, full_h // 2          # rendered at half size, then enlarged
    rng = np.random.default_rng(505)
    x, y = grid_xy(h, w)
    # A paper sweep: bright behind the subject, falling off to the corners, darker floor in front.
    glow = np.exp(-(((x - w * 0.47) / (w * 0.55)) ** 2 + ((y - h * 0.42) / (h * 0.62)) ** 2))
    backdrop = mix(hexrgb("#CDA894"), hexrgb("#F7E6D8"), glow)
    backdrop = backdrop * (1.0 - 0.10 * smoothstep(h * 0.55, h, y))[..., None]
    backdrop = backdrop * (1.0 + 0.008 * fbm(h, w, 120.0, rng, octaves=3))[..., None]
    cx, bottom, scale = w * 0.5, h * 0.86, 2.05
    shadow = 0.40 * soft_ellipse(h, w, cx + 40, bottom - 10, 300 * scale, 40 * scale, 26 * scale)
    shadow = np.maximum(shadow, 0.22 * soft_ellipse(h, w, cx + 150, bottom - 60, 380 * scale, 110 * scale, 70 * scale))
    backdrop *= (1.0 - shadow)[..., None]

    parts, decals = plush_bunny(cx, bottom, scale)
    layer_rgb, layer_alpha, (bx0, by0) = render_toy(parts, decals, 2, rng, light_dir(-0.5, -0.6, 0.62), fur_px=4.0)
    paste_layer(backdrop, layer_rgb, layer_alpha, bx0, by0)
    del layer_rgb, layer_alpha
    r2 = ((x - w / 2) / (w / 2)) ** 2 * 0.5 + ((y - h / 2) / (h / 2)) ** 2 * 0.5
    backdrop *= (1.0 - 0.22 * r2 ** 1.4)[..., None]
    half = Image.fromarray(to_uint8(backdrop))
    del backdrop, glow, shadow
    big = np.array(half.resize((full_w, full_h), Image.Resampling.LANCZOS))
    del half
    for top in range(0, full_h, 600):        # fine sensor grain at full size, a strip at a time
        strip = big[top : top + 600].astype(np.float32)
        strip += rng.standard_normal((strip.shape[0], full_w, 1), dtype=np.float32) * 1.4
        big[top : top + 600] = np.clip(strip + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(big).save(out / "05_very_large.jpg", quality=85)


# =============================================================================
# Tricky inputs (samples/tricky): the app must stay calm and kind with these
# =============================================================================

def pebble_texture(w: int, h: int, rng: np.random.Generator) -> Image.Image:
    """Wet beach pebbles filling the whole frame: busy, with no main subject."""
    ss = 2
    img = Image.new("RGB", (w * ss, h * ss), "#4A4440")
    d = ImageDraw.Draw(img)
    tones = ("#8C8279", "#B7ADA2", "#6F7A80", "#A9775A", "#D8D2C8", "#5E6B5A", "#9A8F7A",
             "#C29A7A", "#7D8C9A", "#E3DED6", "#6B5D57", "#A3A89A", "#B8846A", "#8E9EA8")
    for _ in range(4200):
        cx, cy = rng.uniform(-20, w + 20) * ss, rng.uniform(-20, h + 20) * ss
        rx = rng.uniform(9, 26) * ss
        ry = rx * rng.uniform(0.55, 0.95)
        base = hexrgb(tones[int(rng.integers(len(tones)))]) * rng.uniform(0.85, 1.1)
        shadow = tuple(int(v) for v in to_uint8(base * 0.45))
        body = tuple(int(v) for v in to_uint8(base))
        shine = tuple(int(v) for v in to_uint8(np.minimum(base * 1.25 + 0.08, 1.0)))
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=shadow)
        d.ellipse([cx - rx * 0.92, cy - ry * 0.95, cx + rx * 0.88, cy + ry * 0.82], fill=body)
        d.ellipse([cx - rx * 0.55, cy - ry * 0.7, cx - rx * 0.05, cy - ry * 0.3], fill=shine)
    small = img.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
    arr = from_uint8(small)
    arr += rng.standard_normal((h, w, 1), dtype=np.float32) * 0.02
    return Image.fromarray(to_uint8(arr))


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def huge_header_png() -> bytes:
    """A tiny, well-formed PNG whose header claims 40000 x 40000 pixels."""
    ihdr = struct.pack(">IIBBBBB", 40000, 40000, 8, 6, 0, 0, 0)
    row = b"\x00" + b"\x00" * 16
    idat = zlib.compress(row * 4, 9)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")


def grey16_picture(w: int, h: int) -> Image.Image:
    """A 16-bit greyscale picture using the whole 0..65535 range: a gradient and a round critter."""
    x, y = grid_xy(h, w)
    background = 9000.0 + 30000.0 * (y / h) + 4000.0 * (x / w)
    critter = (circle(w * 0.5, h * 0.56, h * 0.27) | circle(w * 0.38, h * 0.3, h * 0.08)
               | circle(w * 0.62, h * 0.3, h * 0.08))
    eyes = circle(w * 0.44, h * 0.52, h * 0.028) | circle(w * 0.56, h * 0.52, h * 0.028)
    body_cover = np.clip(0.5 - critter.sdf(x, y), 0.0, 1.0)
    eye_cover = np.clip(0.5 - eyes.sdf(x, y), 0.0, 1.0)
    shading = 64000.0 - 9000.0 * np.clip((y - h * 0.3) / (h * 0.55), 0.0, 1.0)
    value = background * (1.0 - body_cover) + shading * body_cover
    value = value * (1.0 - eye_cover) + 1500.0 * eye_cover
    arr = np.clip(np.rint(value), 0, 65535).astype(np.uint16)
    return Image.fromarray(arr)


def make_tricky(out: Path) -> None:
    folder = out / "tricky"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)

    pebble_texture(1400, 1050, rng).save(folder / "no_subject.jpg", quality=86)
    (folder / "corrupt.png").write_bytes(b"\x13\x37" + rng.integers(0, 256, 30_000, dtype=np.uint8).tobytes())
    (folder / "empty.png").write_bytes(b"")
    (folder / "not_a_picture.png").write_text(
        "Shopping list\n- oat milk\n- apples\n- birthday card for Sam\n", encoding="utf-8"
    )

    c = Canvas(600, 675, ss=2, background="#2A9D8F")
    draw_bird(c, scale=0.75)
    bird = c.image().convert("RGB")
    whole = io.BytesIO()
    bird.save(whole, "JPEG", quality=90)
    data = whole.getvalue()
    (folder / "truncated.jpg").write_bytes(data[: len(data) // 2])

    (folder / "huge_header.png").write_bytes(huge_header_png())

    c = Canvas(520, 500, ss=2, background="#FFFFFF")
    draw_bee(c)
    c.image().convert("RGB").convert("CMYK").save(folder / "cmyk.jpg", quality=90)

    # Stored lying on its side; EXIF orientation 6 says "turn 90 degrees clockwise to view".
    c = Canvas(600, 700, ss=2, background="#E6F0FA")
    draw_mochi(c)
    upright = c.image().convert("RGB")
    exif = Image.Exif()
    exif[0x0112] = 6
    upright.transpose(Image.Transpose.ROTATE_90).save(folder / "rotated_exif.jpg", quality=90, exif=exif.tobytes())

    grey16_picture(640, 480).save(folder / "grey16.png")


# =============================================================================
# Command line
# =============================================================================

MAKERS: dict[str, Callable[[Path], None]] = {
    "01": make_01, "02": make_02, "03": make_03, "04": make_04, "05": make_05,
    "06": make_06, "07": make_07, "08": make_08, "09": make_09, "tricky": make_tricky,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PetMaker's sample pictures.")
    parser.add_argument("which", nargs="*", metavar="NAME",
                        help=f"what to make (default: all): {', '.join(MAKERS)}")
    parser.add_argument("--out", type=Path, default=SAMPLES, help="output folder (default: samples/)")
    args = parser.parse_args(argv)
    unknown = [name for name in args.which if name not in MAKERS]
    if unknown:
        parser.error(f"unknown sample(s): {', '.join(unknown)}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for name in args.which or list(MAKERS):
        t = time.perf_counter()
        MAKERS[name](args.out)
        log.info("%-7s %5.1f s", name, time.perf_counter() - t)
    total = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    log.info("done in %.1f s; %s holds %.1f MB", time.perf_counter() - started, args.out, total / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
