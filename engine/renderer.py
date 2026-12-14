"""Draws a pet picture in a pose. Shared by the desktop pet and the wizard's preview.

Two looks. The smooth look draws the cut-out picture squashed, tilted and
moved by the pose. The pixel-art look never bends the picture: it shows the
frame of ``engine.frames`` that matches what the pet is doing, scaled up by a
whole number, like a classic sprite."""
from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainter, QPixmap

from engine import frames as pixel_frames
from engine.pose import Pose
from imaging import anchor, pixelate
from imaging.convert import pil_to_qimage

log = logging.getLogger(__name__)

EDGE_FLOOR = 8  # scaled edge alpha below this becomes 0: invisible pixels would still catch clicks
NIGHT = (0.42, 0.42, 0.6)  # colour multipliers of the sleeping overlay
_FRAME_CACHE: "OrderedDict[tuple, pixel_frames.FrameSet]" = OrderedDict()  # resizing must not rebuild frames


class PetSprite:
    """The picture scaled once for the screen, plus where its feet are.

    ``width``/``height``/``foot`` are logical px; the pixmap itself has
    ``dpr`` x as many device pixels, so it stays sharp on scaled displays.
    The sprite always faces right: a picture that looks left is mirrored once.
    """

    def __init__(
        self,
        cutout: Image.Image,
        height_px: int,
        pixel_art: bool = False,
        pixel_grid: int = 32,
        dpr: float = 1.0,
        faces_left: bool = False,
    ) -> None:
        self.dpr = dpr if dpr > 0 else 1.0
        self.pixel_art = pixel_art
        img = anchor.trim(cutout.convert("RGBA"), pad=0)
        if faces_left:
            img = ImageOps.mirror(img)
        target = max(8, round(max(8, int(height_px)) * self.dpr))
        self.frames: pixel_frames.FrameSet | None = None
        if pixel_art and img.width > 1:
            self._build_frames(img, max(8, int(pixel_grid)), target)
            return
        scale = target / img.height
        size = (max(1, round(img.width * scale)), target)
        # Resample with premultiplied alpha so edges don't pick up a dark rim.
        scaled = img.convert("RGBa").resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0).convert("RGBA")
        scaled = _floor_alpha(scaled, EDGE_FLOOR)
        try:
            a = anchor.find_anchor(scaled)
            fx, fy = a.foot_x + 0.5, a.foot_y + 1.0
        except ValueError:
            fx, fy = scaled.width / 2.0, float(scaled.height)
        self.image = scaled
        self.pixmap = _pixmap(scaled, self.dpr)
        self.night = _pixmap(_night(scaled), self.dpr)
        self.width = scaled.width / self.dpr
        self.height = scaled.height / self.dpr
        self.foot = (fx / self.dpr, fy / self.dpr)

    def _build_frames(self, img: Image.Image, grid: int, target: int) -> None:
        fs = _frame_set(img, grid)
        k = max(1, round(target / fs.figure[1]))
        self.frames, self.k = fs, k
        self._pixmaps: dict[str, list[tuple[QPixmap, QPixmap]]] = {}
        self._boxes: dict[str, list[tuple[float, float, float, float]]] = {}
        cw, ch = fs.size
        left = cw // 2  # the feet stand at the centre of the canvas' bottom row
        for name, anim in fs.anims.items():
            maps, boxes = [], []
            for frame in anim.frames:
                big = Image.fromarray(frame, "RGBA").resize((cw * k, ch * k), Image.Resampling.NEAREST)
                maps.append((_pixmap(big, self.dpr), _pixmap(_night(big), self.dpr)))
                b = pixel_frames.frame_bounds(frame) or (left, ch - 1, left + 1, ch)
                boxes.append(tuple(v * k / self.dpr for v in (b[0] - left, b[1] - ch, b[2] - left, b[3] - ch)))
            self._pixmaps[name], self._boxes[name] = maps, boxes
        first = fs.anims["idle"].frames[0]
        self.image = Image.fromarray(first, "RGBA").resize((cw * k, ch * k), Image.Resampling.NEAREST)
        self.pixmap, self.night = self._pixmaps["idle"][0]
        self.width = fs.figure[0] * k / self.dpr
        self.height = fs.figure[1] * k / self.dpr
        self.foot = (self.width / 2.0, self.height)
        self._canvas = (cw * k / self.dpr, ch * k / self.dpr, left * k / self.dpr)

    def paint(self, painter: QPainter, feet: QPointF, pose: Pose) -> None:
        """Draw the sprite with its feet at ``feet`` (painter coordinates)."""
        if pose.alpha <= 0.0:
            return
        if self.frames is not None:
            self._paint_frame(painter, feet, pose)
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self.pixel_art)
        painter.translate(feet.x() + pose.dx, feet.y() + pose.dy)
        if pose.rot:
            px, py = pose.pivot or (0.0, 0.0)
            painter.translate(px, py)
            painter.rotate(pose.rot)
            painter.translate(-px, -py)
        sx = -pose.sx if pose.flip else pose.sx
        if abs(sx) < 1e-3 or abs(pose.sy) < 1e-3:
            painter.restore()
            return
        painter.scale(sx, pose.sy)
        target = QRectF(-self.foot[0], -self.foot[1], self.width, self.height)
        source = QRectF(0, 0, self.pixmap.width(), self.pixmap.height())
        painter.setOpacity(max(0.0, min(1.0, pose.alpha)))
        painter.drawPixmap(target, self.pixmap, source)
        if pose.dim > 0.001:
            painter.setOpacity(max(0.0, min(1.0, pose.alpha * pose.dim * 2.0)))
            painter.drawPixmap(target, self.night, source)
        painter.restore()

    def _paint_frame(self, painter: QPainter, feet: QPointF, pose: Pose) -> None:
        name, i = self.frames.pick(pose.state, pose.t)
        pixmap, night = self._pixmaps[name][i]
        w, h, left = self._canvas
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        # Whole pixels only: a sprite drawn at a fraction of a pixel smears.
        painter.translate(round(feet.x()), round(feet.y()))
        if pose.flip:
            painter.scale(-1.0, 1.0)
        target = QRectF(-left, -h, w, h)
        source = QRectF(0, 0, pixmap.width(), pixmap.height())
        painter.setOpacity(max(0.0, min(1.0, pose.alpha)))
        painter.drawPixmap(target, pixmap, source)
        if pose.dim > 0.001:
            painter.setOpacity(max(0.0, min(1.0, pose.alpha * pose.dim * 2.0)))
            painter.drawPixmap(target, night, source)
        painter.restore()

    def bounds(self, pose: Pose) -> tuple[float, float, float, float]:
        """(left, top, right, bottom) of the posed drawing, relative to the feet."""
        if self.frames is not None:
            name, i = self.frames.pick(pose.state, pose.t)
            l, t, r, b = self._boxes[name][i]
            return (-r, t, -l, b) if pose.flip else (l, t, r, b)
        fx, fy = self.foot
        sx = -pose.sx if pose.flip else pose.sx
        px, py = pose.pivot or (0.0, 0.0)
        c, s = math.cos(math.radians(pose.rot)), math.sin(math.radians(pose.rot))
        xs, ys = [], []
        for x, y in ((-fx, -fy), (self.width - fx, -fy), (-fx, self.height - fy), (self.width - fx, self.height - fy)):
            x, y = x * sx - px, y * pose.sy - py
            x, y = x * c - y * s, x * s + y * c
            xs.append(x + px + pose.dx)
            ys.append(y + py + pose.dy)
        return min(xs), min(ys), max(xs), max(ys)


def pixel_colors(grid: int) -> int:
    """Palette size of the pixel-art look: finer art keeps more colours."""
    return 32 if grid >= 44 else 24 if grid >= 30 else 16


def _frame_set(img: Image.Image, grid: int) -> pixel_frames.FrameSet:
    """The pixel-art frames for this picture, remembered for the last few
    pictures: changing a pet's size or screen only rescales them."""
    key = (img.size, grid, hashlib.blake2b(img.tobytes(), digest_size=16).digest())
    fs = _FRAME_CACHE.get(key)
    if fs is None:
        art = pixelate.pixelate(img, grid, pixel_colors(grid))
        fs = pixel_frames.build_frames(art)
        _FRAME_CACHE[key] = fs
        while len(_FRAME_CACHE) > 12:
            _FRAME_CACHE.popitem(last=False)
    else:
        _FRAME_CACHE.move_to_end(key)
    return fs


def _floor_alpha(img: Image.Image, floor: int) -> Image.Image:
    lut = [0] * floor + list(range(floor, 256))
    img.putalpha(img.getchannel("A").point(lut))
    return img


def _night(img: Image.Image) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32).copy()
    arr[..., :3] *= np.array(NIGHT, dtype=np.float32)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA")


def _pixmap(img: Image.Image, dpr: float) -> QPixmap:
    pm = QPixmap.fromImage(pil_to_qimage(img))
    pm.setDevicePixelRatio(dpr)
    return pm
