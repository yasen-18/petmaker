"""The pixel-art look: a small, crisp, few-colour version of a cutout.

``pixelate`` returns the art at its true size (one image pixel per art pixel).
The renderer scales it up by a whole number with nearest-neighbour sampling.

How a cell (one art pixel) gets its colour: the figure is resampled so every
cell holds SUBSAMPLES x SUBSAMPLES samples (premultiplied, so soft edges never
pull colours toward black). Each cell's visible samples are split into two
colour groups. A smooth cell takes its plain average. A cell straddling a
hard edge takes the colour of its larger group, so edges stay crisp instead of
turning into muddy in-between shades, unless the smaller group is a small
contrasting detail that no neighbouring cell shows (an eye, a nostril, a
button): then the detail wins, so it does not vanish at low resolution. A
clearly darker minority that is a thin line rather than the rim of a dark area
also wins, so outlines and mouths stay unbroken instead of turning dotted.
"""
from __future__ import annotations

import colorsys
import logging

import numpy as np
from PIL import Image

from imaging.anchor import SOLID_ALPHA, trim

log = logging.getLogger(__name__)

SUBSAMPLES = 8                 # samples per art pixel along each side
MAX_WORK_PIXELS = 1_500_000    # caps the working image for extreme aspect ratios
EDGE_CONTRAST = 0.20           # colour gap between a cell's two groups that makes it a hard edge
DETAIL_SHARE = 0.15            # a contrasting minority covering this much of a cell may survive
LINE_SHARE = 0.25              # a clearly darker minority covering this much of a cell always wins...
LINE_DARKER = 0.12             # ...when it is at least this much darker (keeps thin outlines unbroken)
DETAIL_ERROR = 0.14            # a colour this far from every palette colour earns its own entry
MERGE_DISTANCE = 0.025         # palette colours closer than this are merged
LIGHT_EDGE = 0.55              # figure pixels at least this bright get a dark outline beside them
OUTLINE_VALUE = 0.24           # brightness of the outline colour
NEUTRAL_OUTLINE = (45, 42, 50) # outline for grey/white figures (the app's ink colour)

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
# Weights for colour distances (green matters most to the eye, then blue, then red).
_WEIGHTS = np.array([2.0, 4.0, 3.0], dtype=np.float64) / 9.0
_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_EPS = 1e-6


def pixelate(img: Image.Image, grid_height: int, colors: int = 24, *, outline: bool = True) -> Image.Image:
    """The small RGBA art image: ``grid_height`` pixels tall, hard alpha, at most ``colors`` colours.

    The width follows the figure's aspect ratio (at least 1). With ``outline``
    a 1-pixel dark outline is added beside light edge pixels so the pet stays
    readable on light desktops; the canvas grows by 1 pixel on every side to
    fit it (and the outline adds one colour). Deterministic.
    """
    grid_height = int(grid_height)
    if grid_height < 1:
        raise ValueError("grid_height must be at least 1")
    colors = min(256, max(1, int(colors)))

    figure = _crop_to_figure(img)
    grid_width = max(1, round(figure.width * grid_height / figure.height))
    cells = _cell_samples(figure, grid_width, grid_height)
    opaque, color = _cell_colors(cells)

    art = np.zeros((grid_height, grid_width, 4), dtype=np.uint8)
    if opaque.any():
        palette, index = _reduce_colors(color[opaque], colors)
        art[opaque, :3] = palette[index]
        art[opaque, 3] = 255
    if outline:
        art = _add_outline(art)
    log.debug("pixelated %dx%d -> %dx%d art", figure.width, figure.height, art.shape[1], art.shape[0])
    return Image.fromarray(art, "RGBA")


def _crop_to_figure(img: Image.Image) -> Image.Image:
    """Trim to the solid figure (alpha >= 128) so a faint shadow or glow does not shrink it."""
    rgba = img if img.mode == "RGBA" else img.convert("RGBA")
    lut = [0] * SOLID_ALPHA + [255] * (256 - SOLID_ALPHA)
    solid_box = rgba.getchannel("A").point(lut).getbbox()
    if solid_box is None:
        return trim(rgba, pad=0).convert("RGBA")
    return rgba.crop(solid_box)


def _cell_samples(figure: Image.Image, grid_width: int, grid_height: int) -> np.ndarray:
    """(grid_height, grid_width, n, 4) float32 samples in 0..1, n = k*k samples per cell."""
    k = SUBSAMPLES
    while k > 1 and (grid_width * k) * (grid_height * k) > MAX_WORK_PIXELS:
        k -= 1
    # Pillow premultiplies RGBA while resizing, so transparent pixels add no colour.
    work = figure.resize((grid_width * k, grid_height * k), Image.Resampling.BOX)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    arr = arr.reshape(grid_height, k, grid_width, k, 4).transpose(0, 2, 1, 3, 4)
    return arr.reshape(grid_height, grid_width, k * k, 4)


def _dist2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Weighted squared colour distance over the last axis."""
    d = a - b
    return (d * d) @ _WEIGHTS.astype(a.dtype)


def _group_mean(rgb: np.ndarray, alpha: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weight = alpha * member
    total = weight.sum(axis=2)
    mean = (rgb * weight[..., None]).sum(axis=2) / np.maximum(total, _EPS)[..., None]
    return mean, total


def _shift(arr: np.ndarray, dy: int, dx: int, fill: float | bool = 0) -> np.ndarray:
    """``out[y, x] = arr[y + dy, x + dx]``, with ``fill`` outside the grid."""
    out = np.full_like(arr, fill)
    h, w = arr.shape[:2]
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = arr[ys, xs]
    return out


def _minor_offsets(alpha: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a group of samples sits inside its cell: centroid offsets in -0.5..0.5 (x, y)."""
    n = alpha.shape[2]
    k = int(round(n ** 0.5))
    pos = (np.arange(k, dtype=np.float32) + 0.5) / k - 0.5
    sample_x = np.tile(pos, k)
    sample_y = np.repeat(pos, k)
    weight = alpha * member
    total = np.maximum(weight.sum(axis=2), _EPS)
    return (weight @ sample_x) / total, (weight @ sample_y) / total


def _cell_colors(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which cells are solid (coverage >= 50%) and the colour (0..1 RGB) each one gets."""
    rgb = cells[..., :3]
    alpha = cells[..., 3]
    coverage = alpha.mean(axis=2)
    opaque = coverage >= 0.5
    mean, total = _group_mean(rgb, alpha, np.ones_like(alpha))

    # Two colour groups per cell: start by splitting at the mean brightness,
    # then a few rounds of 2-means in RGB so edges between colours of similar
    # brightness separate too.
    lum = rgb @ _LUMA
    mean_lum = (lum * alpha).sum(axis=2) / np.maximum(total, _EPS)
    in_a = lum < mean_lum[..., None]
    for _ in range(4):
        mean_a, weight_a = _group_mean(rgb, alpha, in_a)
        mean_b, weight_b = _group_mean(rgb, alpha, ~in_a)
        split = (weight_a > _EPS) & (weight_b > _EPS)
        closer_a = _dist2(rgb, mean_a[:, :, None, :]) < _dist2(rgb, mean_b[:, :, None, :])
        in_a = np.where(split[..., None], closer_a, in_a)
    mean_a, weight_a = _group_mean(rgb, alpha, in_a)
    mean_b, weight_b = _group_mean(rgb, alpha, ~in_a)
    split = (weight_a > _EPS) & (weight_b > _EPS)
    gap2 = np.where(split, _dist2(mean_a, mean_b), 0.0)

    share_a = weight_a / np.maximum(total, _EPS)
    a_major = share_a >= 0.5
    major = np.where(a_major[..., None], mean_a, mean_b)
    minor = np.where(a_major[..., None], mean_b, mean_a)
    minor_share = np.where(a_major, 1.0 - share_a, share_a)

    edge = gap2 >= EDGE_CONTRAST * EDGE_CONTRAST
    base = np.where(edge[..., None], major, mean)

    # A minority colour survives if no solid neighbour already shows it, that
    # is, no neighbour's colour is closer to it than halfway to the majority.
    candidate = edge & opaque & (minor_share >= DETAIL_SHARE)
    shown = np.zeros_like(candidate)
    for dy, dx in _NEIGHBOURS:
        neighbour = _shift(base, dy, dx)
        neighbour_solid = _shift(opaque, dy, dx, False)
        shown |= neighbour_solid & (_dist2(neighbour, minor) < 0.25 * gap2)
    # Thin dark lines (outlines, mouths) cross many cells as a minority; dropping
    # them wherever a neighbour shows the colour would leave dotted lines. So a
    # clearly darker minority is kept unless it is just the rim of a dark area
    # that carries on, as a majority, in the neighbouring cell on its side.
    in_minor = np.where(a_major[..., None], ~in_a, in_a)
    off_x, off_y = _minor_offsets(alpha, in_minor)
    lean = np.maximum(np.abs(off_x), np.abs(off_y))
    continues = np.zeros_like(candidate)
    for dy, dx, toward in ((0, 1, off_x), (0, -1, -off_x), (1, 0, off_y), (-1, 0, -off_y)):
        facing = (toward >= 0.6 * lean) | (lean < 0.06)   # centred minorities face every side
        neighbour = _shift(base, dy, dx)
        neighbour_solid = _shift(opaque, dy, dx, False)
        continues |= facing & neighbour_solid & (_dist2(neighbour, minor) < 0.25 * gap2)
    line = (
        edge & opaque & (minor_share >= LINE_SHARE) & ~continues
        & (minor @ _LUMA <= major @ _LUMA - LINE_DARKER)
    )
    detail = (candidate & ~shown) | line
    color = np.where(detail[..., None], minor, base)
    return opaque, np.clip(color, 0.0, 1.0)


# --- colour reduction -------------------------------------------------------

def _reduce_colors(pixels: np.ndarray, colors: int) -> tuple[np.ndarray, np.ndarray]:
    """Palette (uint8, at most ``colors`` rows) and each pixel's palette index."""
    q = np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.int64)
    packed = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    unique, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    uniq_rgb = np.stack([(unique >> 16) & 255, (unique >> 8) & 255, unique & 255], axis=1) / 255.0
    weights = counts.astype(np.float64)

    if len(unique) <= colors:
        palette = uniq_rgb
    else:
        palette = _median_cut(uniq_rgb, weights, colors)
        palette = _kmeans(uniq_rgb, weights, palette)
        palette = _keep_details(uniq_rgb, weights, palette, colors)
    # Soft edges leave many almost-identical shades; one colour per flat area looks cleaner.
    palette = _merge_close(uniq_rgb, weights, palette)
    assign = _nearest(uniq_rgb, palette)
    palette8 = np.clip(np.rint(palette * 255.0), 0, 255).astype(np.uint8)
    return palette8, assign[inverse.reshape(-1)]


def _nearest(cols: np.ndarray, palette: np.ndarray) -> np.ndarray:
    return np.argmin(_dist2(cols[:, None, :], palette[None, :, :]), axis=1)


def _weighted_means(cols: np.ndarray, weights: np.ndarray, assign: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    totals = np.bincount(assign, weights=weights, minlength=n)
    sums = np.stack([np.bincount(assign, weights=weights * cols[:, c], minlength=n) for c in range(3)], axis=1)
    return sums / np.maximum(totals, _EPS)[:, None], totals


def _sse(cols: np.ndarray, weights: np.ndarray) -> float:
    mean = (cols * weights[:, None]).sum(axis=0) / weights.sum()
    return float((weights * _dist2(cols, mean)).sum())


def _best_split(cols: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray] | None:
    """The cut along one colour axis that leaves the least total squared error."""
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for channel in range(3):
        order = np.argsort(cols[:, channel], kind="stable")
        c, w = cols[order], weights[order]
        cum_w = np.cumsum(w)[:-1]
        cum_s = np.cumsum(c * w[:, None], axis=0)[:-1]
        cum_q = np.cumsum(c * c * w[:, None], axis=0)[:-1]
        tot_w, tot_s, tot_q = w.sum(), (c * w[:, None]).sum(axis=0), (c * c * w[:, None]).sum(axis=0)
        left = cum_q - cum_s * cum_s / cum_w[:, None]
        right_w = tot_w - cum_w
        right = (tot_q - cum_q) - (tot_s - cum_s) ** 2 / np.maximum(right_w, _EPS)[:, None]
        error = (left + right) @ _WEIGHTS
        cut = int(np.argmin(error)) + 1
        if best is None or error[cut - 1] < best[0] - 1e-12:
            best = (float(error[cut - 1]), order[:cut], order[cut:])
    return best


def _median_cut(cols: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    """Variance-based median cut: keep splitting the box with the most error, at its best cut."""
    boxes: list[tuple[float, np.ndarray]] = [(_sse(cols, weights), np.arange(len(cols)))]
    while len(boxes) < n:
        candidates = [i for i, (err, idx) in enumerate(boxes) if len(idx) > 1 and err > 0]
        if not candidates:
            break
        worst = max(candidates, key=lambda i: boxes[i][0])
        _, idx = boxes.pop(worst)
        split = _best_split(cols[idx], weights[idx])
        if split is None:
            break
        _, left, right = split
        for part in (idx[left], idx[right]):
            boxes.append((_sse(cols[part], weights[part]), part))
    return np.array([(cols[idx] * weights[idx, None]).sum(axis=0) / weights[idx].sum() for _, idx in boxes])


def _kmeans(cols: np.ndarray, weights: np.ndarray, palette: np.ndarray, rounds: int = 8) -> np.ndarray:
    for _ in range(rounds):
        assign = _nearest(cols, palette)
        means, totals = _weighted_means(cols, weights, assign, len(palette))
        updated = means[totals > 0]
        if updated.shape == palette.shape and np.allclose(updated, palette, atol=1e-7):
            break
        palette = updated
    return palette


def _keep_details(cols: np.ndarray, weights: np.ndarray, palette: np.ndarray, colors: int) -> np.ndarray:
    """Give a palette entry to any colour the palette represents badly (small dark eyes, mostly)."""
    for _ in range(4):
        dist = _dist2(cols[:, None, :], palette[None, :, :])
        assign = np.argmin(dist, axis=1)
        error = np.sqrt(dist[np.arange(len(cols)), assign])
        worst = int(np.argmax(error))
        if error[worst] < DETAIL_ERROR:
            break
        if len(palette) >= colors:
            # Drop the entry whose pixels can move to their next-best entry most cheaply.
            order = np.sort(dist, axis=1)
            extra = weights * (order[:, 1] - order[:, 0])
            cost = np.bincount(assign, weights=extra, minlength=len(palette))
            palette = np.delete(palette, int(np.argmin(cost)), axis=0)
        palette = np.vstack([palette, cols[worst]])
        palette = _kmeans(cols, weights, palette, rounds=2)
    return palette


def _merge_close(cols: np.ndarray, weights: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Merge nearly identical palette colours so flat areas stay flat."""
    while len(palette) > 1:
        dist = _dist2(palette[:, None, :], palette[None, :, :])
        np.fill_diagonal(dist, np.inf)
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        if dist[i, j] >= MERGE_DISTANCE * MERGE_DISTANCE:
            break
        assign = _nearest(cols, palette)
        w_i = weights[assign == i].sum()
        w_j = weights[assign == j].sum()
        merged = (palette[i] * w_i + palette[j] * w_j) / max(w_i + w_j, _EPS)
        palette = np.vstack([np.delete(palette, [i, j], axis=0), merged])
    return palette


# --- outline ----------------------------------------------------------------

def _outline_color(edge_rgb: np.ndarray) -> tuple[int, int, int]:
    """A dark shade of the light edge colours (hue kept), or ink for grey figures."""
    r, g, b = (edge_rgb.astype(np.float64).mean(axis=0) / 255.0).tolist()
    hue, sat, _ = colorsys.rgb_to_hsv(r, g, b)
    if sat < 0.08:
        return NEUTRAL_OUTLINE
    rr, gg, bb = colorsys.hsv_to_rgb(hue, min(0.75, sat * 1.2 + 0.25), OUTLINE_VALUE)
    return round(rr * 255), round(gg * 255), round(bb * 255)


def _add_outline(art: np.ndarray) -> np.ndarray:
    """Grow the canvas by 1 px per side and outline the light edge pixels (4-neighbourhood)."""
    h, w = art.shape[:2]
    canvas = np.zeros((h + 2, w + 2, 4), dtype=np.uint8)
    canvas[1:-1, 1:-1] = art
    solid = canvas[..., 3] == 255
    light = solid & ((canvas[..., :3].astype(np.float32) / 255.0) @ _LUMA >= LIGHT_EDGE)
    beside_light = np.zeros_like(solid)
    beside_light[1:, :] |= light[:-1, :]
    beside_light[:-1, :] |= light[1:, :]
    beside_light[:, 1:] |= light[:, :-1]
    beside_light[:, :-1] |= light[:, 1:]
    ring = beside_light & ~solid
    if ring.any():
        transparent = ~solid
        touches_ring = np.zeros_like(solid)
        touches_ring[1:, :] |= transparent[:-1, :]
        touches_ring[:-1, :] |= transparent[1:, :]
        touches_ring[:, 1:] |= transparent[:, :-1]
        touches_ring[:, :-1] |= transparent[:, 1:]
        edge_pixels = canvas[light & touches_ring, :3]
        canvas[ring] = (*_outline_color(edge_pixels), 255)
    return canvas
