"""Pixel-art animation: every move as a few frames, made by moving whole pixels.

This is the look of a classic desktop pet. From one small pixel-art picture
(``imaging.pixelate`` output: hard alpha, few colours, dark outline) each move
is built the way a sprite artist would draw it: the head (rows above the neck)
rides on the body without ever being distorted, the body squashes or stretches
by whole rows, the figure leans by a pixel, hops a few pixels, or twirls by
narrowing. If it finds eyes (small dark spots inside a lighter face) they
blink, and close for sleep. Nothing is rotated or smoothly scaled, so every
frame stays crisp pixel art, and the renderer only ever picks a frame.

All frames share one canvas; the feet stand at the centre of its bottom row.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
N8 = N4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))

BLINK_EVERY = 4.3  # seconds between blinks while standing or looking around
BLINKS_IN = ("idle", "look")

# The pet's state (engine.pose.S values) -> the animation that shows it.
STATE_ANIM = {
    "idle": "idle", "look": "look", "walk": "walk", "hop": "hop", "sit": "sit",
    "sleep": "sleep", "react": "react", "special": "special", "drag": "drag",
    "fall": "fall", "land": "land",
}


@dataclass
class Anim:
    frames: list[np.ndarray]  # each (h, w, 4) uint8, all the same canvas size
    ms: list[int]
    loop: bool
    loop_from: int = 0  # a looping animation repeats from this frame (an intro plays once)

    def index(self, t: float) -> int:
        """The frame to show ``t`` seconds after the animation started."""
        ms = max(0.0, t) * 1000.0
        total = sum(self.ms)
        if ms >= total:
            if not self.loop:
                return len(self.ms) - 1
            head = sum(self.ms[: self.loop_from])
            ms = head + (ms - head) % max(1, total - head)
        acc = 0
        for i, d in enumerate(self.ms):
            acc += d
            if ms < acc:
                return i
        return len(self.ms) - 1


@dataclass
class FrameSet:
    anims: dict[str, Anim]
    size: tuple[int, int]  # canvas (w, h) in art pixels
    figure: tuple[int, int]  # the standing figure (w, h) in art pixels
    has_eyes: bool

    def pick(self, state: str, t: float) -> tuple[str, int]:
        """(animation, frame index) for a pet ``t`` seconds into ``state``."""
        name = STATE_ANIM.get(state, "idle")
        if self.has_eyes and name in BLINKS_IN:
            blink = self.anims["blink"]
            length = sum(blink.ms) / 1000.0
            phase = (t % BLINK_EVERY) - (BLINK_EVERY - length)
            if phase >= 0.0:
                return "blink", blink.index(phase)
        return name, self.anims[name].index(t)


# --------------------------------------------------------------------------
# Finding the face
# --------------------------------------------------------------------------
def lum(rgb) -> float:
    return 0.299 * float(rgb[0]) + 0.587 * float(rgb[1]) + 0.114 * float(rgb[2])


def find_eyes(art: np.ndarray) -> list[list[tuple[int, int]]]:
    """Eyes = small dark blobs entirely surrounded by lighter, opaque pixels,
    in the upper part of the figure. Dark clothing touches the outside edge,
    so it never qualifies. Returns 0, 1 or 2 blobs."""
    h, w = art.shape[:2]
    opaque = art[..., 3] > 0
    light = np.array([[lum(art[y, x]) for x in range(w)] for y in range(h)]) if w and h else np.zeros((0, 0))
    dark = opaque & (light < 90)

    seen: set[tuple[int, int]] = set()
    found = []
    for y0 in range(h):
        for x0 in range(w):
            if (x0, y0) in seen or not dark[y0, x0]:
                continue
            blob, q = [], deque([(x0, y0)])
            seen.add((x0, y0))
            while q:
                x, y = q.popleft()
                blob.append((x, y))
                for dx, dy in N4:
                    n = (x + dx, y + dy)
                    if 0 <= n[0] < w and 0 <= n[1] < h and n not in seen and dark[n[1], n[0]]:
                        seen.add(n)
                        q.append(n)
            members = set(blob)
            ring = {(x + dx, y + dy) for x, y in blob for dx, dy in N8} - members
            if any(not (0 <= rx < w and 0 <= ry < h) or not opaque[ry, rx] for rx, ry in ring):
                continue  # touches the outside: part of the outline or clothing
            xs, ys = [p[0] for p in blob], [p[1] for p in blob]
            bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
            if (len(blob) > max(2, 0.04 * w * h) or bw > 0.4 * w or sum(ys) / len(ys) > 0.7 * h
                    or bh < 2                         # a 1-row slit: a mouth or a line
                    or len(blob) < 0.5 * bw * bh):    # hollow or stringy: an outline ring
                continue
            inside = sum(light[y, x] for x, y in blob) / len(blob)
            lighter = sum(1 for x, y in ring if light[y, x] >= inside + 50)
            if lighter >= 0.85 * len(ring):
                found.append(blob)
    if len(found) <= 1:
        return found

    def cy(b):
        return sum(p[1] for p in b) / len(b)

    pairs = [(abs(cy(a) - cy(b)) + 0.5 * abs(len(a) - len(b)), a, b)
             for i, a in enumerate(found) for b in found[i + 1:]]
    _, a, b = min(pairs, key=lambda t: t[0])
    return [a, b] if abs(cy(a) - cy(b)) <= max(2, 0.08 * h) else []


def eyes_variant(art: np.ndarray, eyes, mode: str) -> np.ndarray:
    """mode 'half': top half of each eye lidded; 'closed': a thin line."""
    out = art.copy()
    for blob in eyes:
        members = set(blob)
        ring = {(x + dx, y + dy) for x, y in blob for dx, dy in N8} - members
        lid = Counter(tuple(int(v) for v in art[y, x, :3]) for x, y in ring).most_common(1)[0][0]
        inside = sum(lum(art[y, x]) for x, y in blob) / len(blob)
        # the soft grey fringe a shrunk eye leaves behind: paint it with the
        # lid too, or a closed eye keeps a ghost. Never real dark lines.
        fringe = [(x, y) for x, y in ring if inside + 50 <= lum(art[y, x]) <= lum(lid) - 30]
        top, bot = min(p[1] for p in blob), max(p[1] for p in blob)
        if mode == "closed":
            keep_row = top + round((bot - top) * 0.6)
            paint = [(x, y) for x, y in blob + fringe if y != keep_row]
        else:
            paint = [(x, y) for x, y in blob + fringe if y < top + (bot - top + 1) // 2]
        for x, y in paint:
            out[y, x, :3] = lid
    return out


def find_neck(art: np.ndarray, eyes) -> int:
    """Row where the head ends: the narrowest row in the middle band (a neck,
    if there is one), and never through the eyes. Head = rows above it."""
    h = art.shape[0]
    rows = range(round(h * 0.35), max(round(h * 0.35) + 1, round(h * 0.75)))
    width = {y: int((art[y, :, 3] > 0).sum()) for y in rows}
    neck = min(rows, key=lambda y: (width[y], abs(y - 0.55 * h)))
    if eyes:
        eye_bottom = max(p[1] for blob in eyes for p in blob)
        eye_top = min(p[1] for blob in eyes for p in blob)
        if eye_top <= neck <= eye_bottom + 1:
            neck = eye_bottom + 2
    return max(2, min(h - 2, neck))


# --------------------------------------------------------------------------
# Poses: whole-pixel transforms of the one picture
# --------------------------------------------------------------------------
def render(src: np.ndarray, neck: int, cw: int, ch: int, *, gsx=1.0, bsx=1.0, bsy=1.0,
           lift=0, shear=0, shift=0, drop=0, look=0) -> np.ndarray:
    """Draw ``src`` standing on the bottom row of a cw x ch canvas, centred.

    The head (rows above ``neck``) rides on top of the body, unscaled, so
    faces never get distorted; the body can be squashed or stretched (bsx,
    bsy). drop sinks the head into the body, look slides it sideways. gsx
    scales/mirrors everything horizontally (the twirl), shear leans the figure
    (top moves, feet stay), shift moves it, lift raises it off the floor.
    Every output pixel is copied from exactly one source pixel."""
    bh, bw = src.shape[:2]
    hb = bh - neck
    body_h = max(1, round(hb * bsy))
    body_top = ch - body_h
    head_top = body_top - neck + drop
    fig_top = min(head_top, body_top)
    fig_h = max(1, ch - 1 - fig_top)
    cx, half = cw / 2, bw / 2
    out = np.zeros((ch, cw, 4), np.uint8)
    ox = np.arange(cw, dtype=np.float64)

    def paste(row: np.ndarray, src_row: int, u: np.ndarray) -> None:
        ok = (u >= 0) & (u < bw)
        px = src[src_row, np.clip(u, 0, bw - 1)]
        ok &= px[:, 3] > 0
        row[ok] = px[ok]

    for oy in range(ch):
        y = oy + lift
        if y < fig_top or y >= ch:
            continue
        off = round(shear * (ch - 1 - y) / fig_h) + shift
        if y >= body_top:  # body first: the head is drawn over it
            vb = neck + min(hb - 1, int((y - body_top + 0.5) / bsy))
            paste(out[oy], vb, np.floor((ox - off + 0.5 - cx) / gsx / bsx + half).astype(int))
        if head_top <= y < head_top + neck:
            paste(out[oy], y - head_top, np.floor((ox - off - look + 0.5 - cx) / gsx + half).astype(int))
    return out


def build_frames(art: Image.Image) -> FrameSet:
    """Every move the pet knows, from one pixel-art picture (true size)."""
    base = np.array(art.convert("RGBA"), dtype=np.uint8)
    base[..., 3] = np.where(base[..., 3] >= 128, 255, 0)
    eyes = find_eyes(base)
    half = eyes_variant(base, eyes, "half") if eyes else base
    closed = eyes_variant(base, eyes, "closed") if eyes else base
    neck = find_neck(base, eyes)

    bh, bw = base.shape[:2]
    cw, ch = bw * 3, bh * 2  # roomy; trimmed afterwards
    # Movement in art pixels, scaled to the sprite: tuned on ~32-row art,
    # where one pixel of bob or lean is right; finer art moves more pixels.
    u = max(1, round(bh / 34))  # one small step (a bob, a lift)
    sw = max(1, round(bh / 24))  # one step of lean
    look_px = max(1, round(bw / 14))
    hop = max(2, round(bh * 0.12))
    bob = [0, 1] if bh < 48 else [0, round(bh / 48), round(bh / 24), round(bh / 48)]

    def P(src=base, **kw):
        return render(src, neck, cw, ch, **kw)

    def A(frames, ms, loop, loop_from=0):
        return Anim(frames, ms, loop, loop_from)

    hop_frames = [P(bsy=0.9, bsx=1.05), P(bsy=1.1, bsx=0.95, lift=u), P(lift=hop),
                  P(lift=max(1, hop // 2)), P(bsy=0.9, bsx=1.05), P()]
    anims = {
        "idle": A([P(drop=d) for d in bob], [1200, 1400] if len(bob) == 2 else [900, 260, 1100, 260], True),
        "look": A([P(look=max(1, look_px // 2)), P(look=look_px)], [90, 1500], False),
        "walk": A([P(shear=sw), P(lift=u), P(shear=-sw), P(lift=u)], [160] * 4, True),
        "hop": A(hop_frames, [80, 70, 170, 70, 90, 380], False),
        "sit": A([P(bsy=0.9, bsx=1.04), P(bsy=0.8, bsx=1.08),
                  P(half, bsy=0.8, bsx=1.08), P(half, bsy=0.8, bsx=1.08, drop=u)],
                 [110, 110, 1700, 1500], True, loop_from=2),
        "sleep": A([P(closed, bsy=0.78, bsx=1.1, shear=sw), P(closed, bsy=0.78, bsx=1.1, shear=sw, drop=u)],
                   [1700, 1700], True),
        "react": A([P(closed, bsy=0.85, bsx=1.08)] + hop_frames[1:], [80, 70, 170, 70, 90, 380], False),
        "special": A([P(gsx=s, lift=lift * u) for s, lift in
                      ((1, 0), (.6, 0), (.2, 1), (-.6, 1), (-1, 1), (-1, 1), (-.6, 1), (-.2, 1), (.6, 0), (1, 0))],
                     [80, 70, 70, 70, 80, 450, 70, 70, 70, 300], False),
        "drag": A([P(bsy=1.08, bsx=0.95, shear=sw, shift=-sw), P(bsy=1.08, bsx=0.95, shear=-sw, shift=sw)],
                  [320, 320], True),
        "fall": A([P(bsy=1.08, bsx=0.95), P(bsy=1.12, bsx=0.92)], [90, 90], True),
        "land": A([P(closed, bsy=0.75, bsx=1.12), P(bsy=0.9, bsx=1.05), P()], [100, 130, 220], False),
        "blink": A([P(half), P(closed), P(half)] if eyes else [P()], [60, 120, 60] if eyes else [200], False),
    }
    anims, size = _trim(anims)
    return FrameSet(anims, size, (bw, bh), bool(eyes))


def _trim(anims: dict[str, Anim]) -> tuple[dict[str, Anim], tuple[int, int]]:
    """Crop all frames to the union of what's drawn, keeping the bottom row
    (the floor) and the horizontal centre exactly where they are."""
    frames = [f for a in anims.values() for f in a.frames]
    ch, cw = frames[0].shape[:2]
    min_x, max_x, min_y = cw, -1, ch
    for f in frames:
        ys, xs = np.nonzero(f[..., 3])
        if len(xs):
            min_x, max_x, min_y = min(min_x, int(xs.min())), max(max_x, int(xs.max())), min(min_y, int(ys.min()))
    if max_x < 0:
        return anims, (cw, ch)
    d = max(0, min(min_x, cw - 1 - max_x))
    out = {name: Anim([f[min_y:, d:cw - d].copy() for f in a.frames], a.ms, a.loop, a.loop_from)
           for name, a in anims.items()}
    return out, (cw - 2 * d, ch - min_y)


def frame_bounds(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) of the drawn pixels, exclusive right/bottom."""
    ys, xs = np.nonzero(frame[..., 3])
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


__all__ = ["Anim", "FrameSet", "STATE_ANIM", "build_frames", "frame_bounds", "find_eyes", "render"]
