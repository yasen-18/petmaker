"""Where a pet stands: its visible box and the point between its feet.

Coordinates are pixel indices, like ``bbox``: column ``x`` spans ``[x, x + 1)``
on screen, so the continuous position of ``foot_x`` is ``foot_x + 0.5`` and
the floor line sits at ``foot_y + 1``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

SOLID_ALPHA = 128          # alpha at or above this counts as part of the figure
BAND_FRACTION = 0.06       # the "feet" band is this share of the figure's height...
MIN_BAND_ROWS = 2          # ...but never thinner than this

# The body's width is measured on its central mass (10th..90th percentile of
# the opaque columns, scaled back up) so a thin tail or a raised arm does not
# make the body look wider than it is.
_MASS_LOW, _MASS_HIGH = 0.10, 0.90
_MASS_WIDTH_SCALE = 1.0 / (_MASS_HIGH - _MASS_LOW)

# When the feet band is narrower than this share of the body (a single post),
# or its middle is this far from the body's centre of mass (a tail tip, a
# dragging cape), the foot point slides toward the centre of mass. Between
# the two numbers the pull grows smoothly.
_NARROW_NONE, _NARROW_FULL = 0.35, 0.12
_LOPSIDED_NONE, _LOPSIDED_FULL = 0.12, 0.30


@dataclass
class Anchor:
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1 (inclusive) of alpha >= 128
    foot_x: float                     # centre of the opaque pixels in the bottom band
    foot_y: int                       # bottom opaque row


def alpha_channel(img: Image.Image) -> Image.Image | None:
    """The image's transparency as an "L" image, or None if every pixel is fully visible."""
    bands = img.getbands()
    for name in ("A", "a"):
        if name in bands:
            return img.getchannel(name)
    if "transparency" in img.info:
        try:
            return img.convert("RGBA").getchannel("A")
        except (ValueError, OSError) as exc:  # exotic modes; treat as fully visible
            log.debug("could not read transparency of a %s image: %s", img.mode, exc)
    return None


def _alpha_array(img: Image.Image) -> np.ndarray:
    alpha = alpha_channel(img)
    if alpha is None:
        return np.full((img.height, img.width), 255, dtype=np.uint8)
    return np.asarray(alpha, dtype=np.uint8)


def _smooth_ramp(value: float, start: float, end: float) -> float:
    """0 at ``start``, 1 at ``end`` (either direction), smoothstep in between."""
    t = (value - start) / (end - start)
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def find_anchor(img: Image.Image) -> Anchor:
    """The figure's box and the point it stands on.

    Raises ValueError when no pixel is at least half visible.
    """
    solid = _alpha_array(img) >= SOLID_ALPHA
    rows = np.flatnonzero(solid.any(axis=1))
    if rows.size == 0:
        raise ValueError("nothing in the picture is visible")
    cols = np.flatnonzero(solid.any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1])
    y0, y1 = int(rows[0]), int(rows[-1])
    figure = solid[y0 : y1 + 1, x0 : x1 + 1]
    height, width = figure.shape

    band_rows = min(height, max(MIN_BAND_ROWS, round(height * BAND_FRACTION)))
    band_cols = np.flatnonzero(figure[height - band_rows :].any(axis=0))
    band_left, band_right = int(band_cols[0]), int(band_cols[-1])
    band_mid = (band_left + band_right) / 2.0

    column_mass = figure.sum(axis=0, dtype=np.int64)
    total = float(column_mass.sum())
    xs = np.arange(width, dtype=np.float64)
    mass_x = float((column_mass * xs).sum() / total)
    cumulative = np.cumsum(column_mass) / total
    mass_left = int(np.searchsorted(cumulative, _MASS_LOW))
    mass_right = int(np.searchsorted(cumulative, _MASS_HIGH))
    body_width = max(1.0, min(float(width), (mass_right - mass_left + 1) * _MASS_WIDTH_SCALE))

    spread = (band_right - band_left + 1) / body_width
    offset = abs(band_mid - mass_x) / body_width
    pull = max(
        _smooth_ramp(spread, _NARROW_NONE, _NARROW_FULL),
        _smooth_ramp(offset, _LOPSIDED_NONE, _LOPSIDED_FULL),
    )
    foot_x = x0 + band_mid + pull * (mass_x - band_mid)
    if pull > 0.0:
        log.debug(
            "feet band %.0f..%.0f pulled %.0f%% toward the centre of mass (spread %.2f, offset %.2f)",
            x0 + band_left, x0 + band_right, pull * 100, spread, offset,
        )
    return Anchor(bbox=(x0, y0, x1, y1), foot_x=float(foot_x), foot_y=y1)


def trim(img: Image.Image, pad: int = 2) -> Image.Image:
    """A new image cropped to the visible pixels (alpha > 0) plus ``pad``, kept inside the picture.

    A fully transparent picture gives a 1x1 transparent image.
    """
    alpha = alpha_channel(img)
    box = alpha.getbbox() if alpha is not None else (0, 0, img.width, img.height)
    if box is None:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    pad = max(0, int(pad))
    left, top, right, bottom = box
    crop_box = (
        max(0, left - pad),
        max(0, top - pad),
        min(img.width, right + pad),
        min(img.height, bottom + pad),
    )
    return img.crop(crop_box)
