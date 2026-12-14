"""Cut the character out of one picture.

Routes, tried in order; the first result that looks right wins:

1. "transparency": the picture already has a see-through background.
2. "plain-background": a flat background colour (cartoons, stickers,
   clip-art, product shots on white) is flood-filled from the picture's edge,
   so same-coloured areas *inside* the character (a white face in a black
   outline on white) survive. Anti-aliased edge pixels are un-mixed from the
   background colour, so no fringe shows when the pet stands on a dark desktop.
   When the AI model is around it double-checks the fill.
3. "ai": the u2netp saliency map, cleaned up (main subject, no specks, small
   holes filled), snapped to image edges, colour-cleaned at the edge.
4. "fallback": no usable model -> a looser flood fill from the edge.

The pet window is a per-pixel-alpha layered window and Windows lets clicks
through only where alpha is exactly 0: even alpha 1 catches the mouse. So every
result ends with the background at alpha 0, faint haze below ALPHA_FLOOR
removed and isolated specks dropped.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from appinfo import FriendlyError
from imaging import model, regions

log = logging.getLogger(__name__)

ALPHA_FLOOR = 24  # alpha below this is invisible but would still catch clicks
CLEAR = 16  # an existing alpha below this counts as "transparent"
ANALYSIS_SIDE = 1024  # AI masks are analysed at most this big, then upsampled
MIN_CONFIDENCE = 0.25  # model peak below this: the model sees no subject at all
UNDECIDED = 0.5  # uncertain saliency area above this x the sure area: no clear subject

# Edge un-mixing for flat backgrounds.
EDGE_STEPS = 3  # how far (px) un-mixing may walk in from the background
EDGE_RADIUS = 3  # neighbourhood searched for the pure colour of an edge pixel
EDGE_EXTRA_STEPS = 3  # extra rounds that only explain the explaining pixels
SOLID = 0.97  # estimated coverage at or above this counts as fully opaque
# Widening the flood tolerance when the background is noisier near the
# character than on the picture's edge (JPEG).
FLOOD_WIDEN_ROUNDS = 3
FLOOD_TOL_MAX = 40.0
# JPEG noise sits in a thin band along the character, so a widening may only
# claim pixels near the previous fill. One that reaches further into what was
# kept (a pastel character close to the background colour) is undone.
FLOOD_WIDEN_REACH = 4  # px from the previous fill
FLOOD_WIDEN_FAR = 0.005  # share of the kept area allowed beyond that reach
# Pockets of background colour sealed off by JPEG ringing: the ridge around
# them is at most this far from the background colour (x tolerance, or the
# minimum), lies within POCKET_REACH px of the flood, and the pocket is small
# compared with the character.
POCKET_RIDGE = 3.0
POCKET_RIDGE_MIN = 48.0
POCKET_REACH = 4
POCKET_MAX = 0.02
# Plain background result handed to the AI route when it kept a piece this
# big (share of what it kept) that the AI is sure is background, with an edge
# this close (x tolerance) to the background colour: a soft shadow, not an outline.
PLAIN_DOUBT_PART = 0.03
PLAIN_SOFT_RIM = 2.0
# Edge pixels this close to the background colour (x tolerance, or the
# minimum) may be explained by a loosely fitting purer neighbour (JPEG).
RINGING_SPAN = 2.0
RINGING_SPAN_MIN = 48.0

# AI mask: saliency between these becomes partly see-through (smoothstep).
AI_LOW = 0.3
AI_HIGH = 0.7
# AI mask: which separate pieces belong to the subject.
SUBJECT_RATIO = 0.2  # pieces this big (x the biggest) always stay
SUBJECT_PART_MIN = 0.005  # smaller pieces may stay when sure and close ...
SUBJECT_PART_SALIENCY = 0.7  # ... with at least this mean saliency ...
SUBJECT_PART_GAP = 0.02  # ... within this share of the picture's longest side
CREASE_WIDTH = 0.008  # slits up to ~2x this share of the longest side may be closed ...
CREASE_MIN_SALIENCY = 0.08  # ... where the model saw at least a little of the subject

# Verdict.
TOO_LITTLE = 0.03
TOO_LITTLE_OWN_ALPHA = 0.005  # the picture's own transparency: small is fine
TOO_MUCH = 0.92
SCATTERED = 0.6  # largest piece must hold at least this share of what is kept
FALLBACK_SIDES = 0.12  # fallback: share of the top + side edges the cut-out may cover
FALLBACK_RING = 0.3  # fallback: share of all four edges


@dataclass
class CutoutResult:
    image: Image.Image  # RGBA, same size as input, background alpha = 0
    mask: np.ndarray  # HxW uint8 (the alpha)
    method: str  # "transparency" | "plain-background" | "ai" | "fallback"
    kept_fraction: float  # opaque (alpha >= 128) / all pixels
    looks_ok: bool
    problem: str | None  # None | "too-little" | "too-much" | "scattered"


# --------------------------------------------------------------------------- public API


def cut_out(img: Image.Image, *, segmenter: model.Segmenter | None = None) -> CutoutResult:
    """Separate the character from the background. Never shows a traceback:
    unexpected failures become a FriendlyError."""
    started = time.perf_counter()
    try:
        rgba = np.array(img if img.mode == "RGBA" else img.convert("RGBA"))
    except Exception as exc:
        raise FriendlyError(
            "We couldn't open this picture. Please try a different one.", detail=repr(exc)
        ) from exc
    try:
        result = _cut_out(_Picture(rgba), segmenter)
    except FriendlyError:
        raise
    except MemoryError as exc:
        raise FriendlyError(
            "This picture is too big to work with. Please try a smaller one.", detail=repr(exc)
        ) from exc
    except Exception as exc:
        log.exception("cut-out failed")
        raise FriendlyError(
            "Something went wrong while cutting out your picture. Please try again, "
            "or pick a different picture.",
            detail=repr(exc),
        ) from exc
    log.info(
        "cut-out %dx%d: %s, kept %.1f%%, %s in %.2f s",
        rgba.shape[1],
        rgba.shape[0],
        result.method,
        result.kept_fraction * 100,
        "looks ok" if result.looks_ok else f"problem={result.problem}",
        time.perf_counter() - started,
    )
    return result


def apply_mask(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """The picture with its alpha replaced by ``mask`` (HxW uint8); RGB is kept as is.

    Exact and cheap, for the touch-up editor. A bool mask means 0/255, a float
    mask with values up to 1 means 0..1. A mask of another size is resized.
    """
    rgba = img.convert("RGBA") if img.mode != "RGBA" else img.copy()
    m = np.asarray(mask)
    if m.dtype == bool:
        m = m.astype(np.uint8) * 255
    elif m.dtype != np.uint8:
        m = m.astype(np.float32)
        if m.size and float(np.nanmax(m)) <= 1.0:
            m = m * 255.0
        m = np.clip(np.nan_to_num(np.rint(m)), 0, 255).astype(np.uint8)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    layer = Image.fromarray(np.ascontiguousarray(m))
    if layer.size != rgba.size:
        log.warning("apply_mask: resizing a %s mask to %s", layer.size, rgba.size)
        layer = layer.resize(rgba.size, Image.Resampling.BILINEAR)
    rgba.putalpha(layer)
    return rgba


def clean_alpha(img: Image.Image, floor: int = ALPHA_FLOOR) -> Image.Image:
    """Alpha below ``floor`` becomes exactly 0 (no invisible, clickable dust)."""
    rgba = img.convert("RGBA") if img.mode != "RGBA" else img.copy()
    floor = int(min(max(floor, 0), 256))
    if floor:
        lut = [0] * floor + list(range(floor, 256))
        rgba.putalpha(rgba.getchannel("A").point(lut))
    return rgba


# --------------------------------------------------------------------------- pipeline


class _Picture:
    """The input as arrays, plus lazily computed shared analysis."""

    def __init__(self, rgba: np.ndarray) -> None:
        self.rgba = rgba
        self.rgb = np.ascontiguousarray(rgba[:, :, :3])
        self.alpha = np.ascontiguousarray(rgba[:, :, 3])
        self.h, self.w = self.alpha.shape
        self.has_alpha = bool(self.alpha.size) and int(self.alpha.min()) < 255
        self._border: _Border | None = None
        self._border_done = False
        self._small_rgb: np.ndarray | None = None

    @property
    def border(self) -> _Border | None:
        if not self._border_done:
            self._border = _analyse_border(self.rgb, self.alpha)
            self._border_done = True
        return self._border

    @property
    def small_rgb(self) -> np.ndarray:
        """The picture scaled to fit ANALYSIS_SIDE (the picture itself if smaller)."""
        if self._small_rgb is None:
            longest = max(self.h, self.w)
            if longest <= ANALYSIS_SIDE:
                self._small_rgb = self.rgb
            else:
                scale = ANALYSIS_SIDE / longest
                size = (max(1, round(self.w * scale)), max(1, round(self.h * scale)))
                small = Image.fromarray(self.rgb).resize(
                    size, Image.Resampling.LANCZOS, reducing_gap=2.0
                )
                self._small_rgb = np.asarray(small)
        return self._small_rgb


class _Saliency:
    """Runs the model at most once per picture and remembers the answer."""

    def __init__(self, segmenter: model.Segmenter | None, picture: _Picture) -> None:
        self._segmenter = segmenter
        self._picture = picture
        self._tried = False
        self._small: np.ndarray | None = None
        self._full: np.ndarray | None = None
        self.peak = 0.0

    def small(self) -> np.ndarray | None:
        """Saliency at analysis size, or None when the model is unusable."""
        if not self._tried:
            self._tried = True
            self._small = self._run()
        return self._small

    def _run(self) -> np.ndarray | None:
        segmenter = self._segmenter
        try:
            if segmenter is None or not segmenter.available:
                return None
            rgb = self._picture.small_rgb
            if hasattr(segmenter, "predict_with_confidence"):
                sal, self.peak = segmenter.predict_with_confidence(rgb)
            else:
                sal, self.peak = segmenter.predict(rgb), 1.0
            sal = np.asarray(sal, dtype=np.float32)
            if sal.shape != rgb.shape[:2]:
                raise RuntimeError(f"saliency map has shape {sal.shape}, expected {rgb.shape[:2]}")
            return sal
        except Exception:
            log.warning("AI cut-out failed; using the colour-based fallback", exc_info=True)
            return None

    @property
    def ran(self) -> bool:
        return self._small is not None

    @property
    def confident(self) -> bool:
        return self.ran and self.peak >= MIN_CONFIDENCE

    def full(self) -> np.ndarray | None:
        """Saliency at the picture's full size."""
        small = self.small()
        if small is None:
            return None
        if self._full is None:
            p = self._picture
            self._full = _resize_float(small, p.w, p.h)
        return self._full


Route = Callable[[_Picture, _Saliency], "CutoutResult | None"]


def _cut_out(picture: _Picture, segmenter: model.Segmenter | None) -> CutoutResult:
    if picture.alpha.size == 0:
        empty = np.zeros((picture.h, picture.w), dtype=np.uint8)
        return CutoutResult(Image.fromarray(picture.rgba), empty, "transparency", 0.0, False, "too-little")
    if segmenter is None:
        segmenter = model.get_segmenter()
    saliency = _Saliency(segmenter, picture)
    candidates: list[CutoutResult] = []
    routes: tuple[Route, ...] = (_route_transparency, _route_plain, _route_ai, _route_fallback)
    for route in routes:
        try:
            result = route(picture, saliency)
        except MemoryError:
            raise
        except Exception:
            log.exception("cut-out route %s failed", route.__name__)
            continue
        if result is None:
            continue
        log.debug("route %s: kept %.3f problem=%s", result.method, result.kept_fraction, result.problem)
        if result.looks_ok:
            return result
        candidates.append(result)
        if result.method == "transparency" and result.problem != "too-much":
            # The picture's own transparency is the strongest hint there is; the
            # other routes would only guess at colours hidden under it.
            return result
    if candidates:
        return candidates[0]
    # Nothing could run at all: hand over the whole picture for touching up.
    alpha = np.full((picture.h, picture.w), 255, dtype=np.uint8)
    return _finish(picture, alpha, picture.rgb, "fallback")


# --------------------------------------------------------------------------- route 1


def _has_transparency(alpha: np.ndarray) -> bool:
    clear = alpha < CLEAR
    if clear.mean() >= 0.01:
        return True
    ring = np.concatenate([clear[0], clear[-1], clear[:, 0], clear[:, -1]])
    return bool(ring.mean() >= 0.1)


def _route_transparency(picture: _Picture, _saliency: _Saliency) -> CutoutResult | None:
    if not picture.has_alpha or not _has_transparency(picture.alpha):
        return None
    return _finish(picture, picture.alpha.copy(), picture.rgb, "transparency", speck_ratio=0.001, speck_min=4)


# --------------------------------------------------------------------------- route 2 + 4


@dataclass
class _Border:
    color: np.ndarray  # float32 (3,), the background colour at the picture's centre
    coef: np.ndarray  # (k, 3) background colour as a smooth surface (see _surface_terms)
    noise: float  # how much background pixels typically stray from it
    match: float  # share of the edge ring that matches it
    sides: tuple[float, float, float, float]  # top, bottom, left, right shares

    @property
    def plain(self) -> bool:
        top, _bottom, left, right = self.sides
        # Photos and portraits often cut the subject off at the bottom edge.
        return self.match >= 0.8 or (min(top, left, right) >= 0.9 and self.match >= 0.6)

    def flood_tolerance(self, loose: bool) -> float:
        if loose:
            return float(np.clip(4.0 * self.noise + 30.0, 36.0, 64.0))
        return float(np.clip(3.0 * self.noise + 12.0, 14.0, 40.0))

    def colors(self, h: int, w: int) -> np.ndarray:
        """The background colour at every pixel (HxWx3 float32)."""
        xn = ((np.arange(w, dtype=np.float32) + 0.5) / w - 0.5)[np.newaxis, :]
        yn = ((np.arange(h, dtype=np.float32) + 0.5) / h - 0.5)[:, np.newaxis]
        terms = (1.0, xn, yn, xn * xn, xn * yn, yn * yn)[: self.coef.shape[0]]
        out = np.empty((h, w, 3), dtype=np.float32)
        for c in range(3):
            plane = np.zeros((h, w), dtype=np.float32)
            for term, k in zip(terms, self.coef[:, c]):
                plane += np.float32(k) * term
            out[:, :, c] = plane
        return np.clip(out, 0.0, 255.0, out=out)


def _surface_terms(xn: np.ndarray, yn: np.ndarray) -> np.ndarray:
    """Design matrix of the background surface: 1, x, y, x^2, xy, y^2 (x, y in -0.5..0.5)."""
    return np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=1)


def _analyse_border(rgb: np.ndarray, alpha: np.ndarray) -> _Border | None:
    """Model the background from the picture's edge ring.

    Starts from the ring's dominant colour, then fits a smooth surface
    (constant, linear or quadratic per channel, depending on how much of the
    ring it can see) so gradients and vignettes count as plain backgrounds
    too. The character where it touches the edge does not fit and is left out.
    """
    h, w = alpha.shape
    rw = int(np.clip(round(min(h, w) / 128), 1, 4))
    yy, xx = np.mgrid[0:h, 0:w]
    ring_parts = [
        (slice(0, rw), slice(None)),
        (slice(max(h - rw, rw), h), slice(None)),
        (slice(rw, h - rw), slice(0, rw)),
        (slice(rw, h - rw), slice(max(w - rw, rw), w)),
    ]
    colors = np.concatenate([rgb[part].reshape(-1, 3) for part in ring_parts]).astype(np.float32)
    alphas = np.concatenate([alpha[part].reshape(-1) for part in ring_parts])
    xs = np.concatenate([xx[part].reshape(-1) for part in ring_parts])
    ys = np.concatenate([yy[part].reshape(-1) for part in ring_parts])
    side = np.concatenate([np.full(alpha[part].size, i) for i, part in enumerate(ring_parts)])
    opaque = alphas >= CLEAR
    if opaque.sum() < max(4, 0.05 * alphas.size):
        return None
    oc, oside = colors[opaque], side[opaque]
    terms = _surface_terms((xs[opaque] + 0.5) / w - 0.5, (ys[opaque] + 0.5) / h - 0.5)
    # Dominant colour: the fullest cell of a coarse 16-level colour grid, then
    # refined to the median of the colours near it.
    q = (oc // 16).astype(np.int32)
    key = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    center = np.median(oc[key == np.bincount(key, minlength=4096).argmax()], axis=0)
    for _ in range(2):
        near = np.linalg.norm(oc - center, axis=1) <= 24.0
        if not near.any():
            break
        center = np.median(oc[near], axis=0)
    inliers = np.linalg.norm(oc - center, axis=1) <= 24.0
    coef = center[np.newaxis, :].astype(np.float64)
    resid = np.linalg.norm(oc - center, axis=1)
    for _ in range(4):
        k = _surface_size(inliers, oside)
        if int(inliers.sum()) < 3 * k:
            break
        coef, *_ = np.linalg.lstsq(terms[inliers, :k], oc[inliers].astype(np.float64), rcond=None)
        resid = np.linalg.norm(oc - (terms[:, :k] @ coef).astype(np.float32), axis=1)
        spread = float(np.percentile(resid[inliers], 90))
        grown = resid <= max(3.0 * spread + 6.0, 12.0)
        if np.array_equal(grown, inliers) or not grown.any():
            break
        inliers = grown
    noise = float(np.percentile(resid[inliers], 90)) if inliers.any() else 24.0
    tolerance = float(np.clip(2.5 * noise + 6.0, 10.0, 32.0))
    match = np.ones(alphas.size, dtype=bool)  # transparent ring pixels count as background
    match[opaque] = resid <= tolerance
    sides = tuple(float(match[side == i].mean()) if (side == i).any() else 1.0 for i in range(4))
    mid = _surface_terms(np.zeros(1), np.zeros(1))[:, : coef.shape[0]] @ coef
    return _Border(
        np.clip(mid[0], 0, 255).astype(np.float32),
        np.asarray(coef, dtype=np.float64),
        noise,
        float(match.mean()),
        sides,  # type: ignore[arg-type]
    )


def _surface_size(inliers: np.ndarray, side: np.ndarray) -> int:
    """How many surface terms the visible background supports: a quadratic
    needs it on all four sides, a slope on two; otherwise a flat colour."""
    seen = sum(
        1 for i in range(4) if (side == i).any() and float(inliers[side == i].mean()) >= 0.25
    )
    return 6 if seen == 4 else 3 if seen >= 2 else 1


def _route_plain(picture: _Picture, saliency: _Saliency) -> CutoutResult | None:
    border = picture.border
    if border is None or not border.plain:
        return None
    result = _flood_cutout(picture, border, saliency, loose=False)
    if result.problem == "too-little" and border.coef.shape[0] > 1:
        # Smooth shading filling the whole frame (a close-up) passes for a
        # gradient backdrop too; the fill then takes everything. Not plain.
        log.debug("plain background: the gradient swallowed the picture")
        return None
    return result


def _route_fallback(picture: _Picture, saliency: _Saliency) -> CutoutResult | None:
    if saliency.ran:
        return None  # the model answered; a looser fill would only second-guess it
    border = picture.border
    if border is None:
        return None
    return _flood_cutout(picture, border, None, loose=True)


def _flood_cutout(
    picture: _Picture, border: _Border, saliency: _Saliency | None, loose: bool
) -> CutoutResult:
    bg = border.colors(picture.h, picture.w)
    dist = _color_distance(picture.rgb, bg)
    dist[picture.alpha < CLEAR] = 0.0
    tolerance = border.flood_tolerance(loose)
    bg_like, flooded, tolerance = _adaptive_flood(dist, tolerance)
    flooded = _absorb_pockets(flooded, bg_like, dist, tolerance)
    sal: np.ndarray | None = None
    if saliency is not None and saliency.small() is not None and saliency.confident:
        sal = saliency.full()
        assert sal is not None
        flooded = _restore_leaks(flooded, sal)
        flooded = _drop_enclosed_background(flooded, bg_like, sal)
    # The noise level the final tolerance implies (inverse of flood_tolerance).
    noise = max(border.noise, (tolerance - 12.0) / 3.0)
    alpha, rgb = _unmix_edges(picture.rgb, dist, flooded, bg, tolerance, noise)
    alpha8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    result = _finish(picture, alpha8, rgb, "fallback" if loose else "plain-background")
    if result.looks_ok and sal is not None and _soft_background_kept(result.mask >= 128, sal, dist, tolerance):
        # The fill kept a shadow or a lit patch of the wall: let the AI route try.
        result.looks_ok, result.problem = False, "too-much"
    return result


def _soft_background_kept(kept: np.ndarray, sal: np.ndarray, dist: np.ndarray, tolerance: float) -> bool:
    """Did the fill keep a sizeable piece the AI is sure is background, and
    whose outer edge fades into the background (a floor shadow, a spotlight)?

    A pale part of a character the AI misses (see-through wings) has a real
    outline: its edge is far from the background colour, so it stays.
    """
    total = int(kept.sum())
    doubt = kept & (sal < 0.15)
    if total == 0 or int(doubt.sum()) < PLAIN_DOUBT_PART * total:
        return False
    labels, found = regions.label(doubt)
    rim = kept & regions.dilate(~kept, 1)
    rim_labels, rim_dist = labels[rim], dist[rim]
    for reg in found:
        if reg.area < PLAIN_DOUBT_PART * total:
            continue
        edge = rim_dist[rim_labels == reg.label]
        if edge.size >= 16 and float(np.median(edge)) < PLAIN_SOFT_RIM * tolerance:
            log.info("plain background: kept a soft-edged piece the AI sees as background")
            return True
    return False


def _adaptive_flood(dist: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Flood the background from the picture's edge; returns (background-like,
    flooded, final tolerance).

    JPEG keeps a flat background exact far from the character but leaves noise
    around it that the edge ring never shows. When the flooded pixels next to
    the character crowd against the tolerance, it is too tight: widen it.
    """
    bg_like = dist <= tolerance
    flooded = regions.border_connected(bg_like)
    for _ in range(FLOOD_WIDEN_ROUNDS):
        if tolerance >= FLOOD_TOL_MAX:
            break
        band = flooded & regions.dilate(~flooded, 3)
        if int(band.sum()) < 32 or float(np.percentile(dist[band], 90)) <= 0.5 * tolerance:
            break
        wider = min(1.5 * tolerance, FLOOD_TOL_MAX)
        wider_like = dist <= wider
        wider_flood = regions.border_connected(wider_like)
        far = wider_flood & ~regions.dilate(flooded, FLOOD_WIDEN_REACH)
        if int(far.sum()) > FLOOD_WIDEN_FAR * max(1, int((~flooded).sum())):
            log.debug("plain background: widening to %.1f would eat into the character; kept %.1f", wider, tolerance)
            break
        tolerance, bg_like, flooded = wider, wider_like, wider_flood
        log.debug("plain background: tolerance widened to %.1f", tolerance)
    return bg_like, flooded, tolerance


def _color_distance(rgb: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Per pixel distance to the background colour (HxWx3, or one colour)."""
    bg = np.asarray(bg, dtype=np.float32)
    acc = np.zeros(rgb.shape[:2], dtype=np.float32)
    for c in range(3):
        diff = rgb[:, :, c].astype(np.float32) - bg[..., c]
        acc += diff * diff
    return np.sqrt(acc, out=acc)


def _absorb_pockets(
    flooded: np.ndarray, bg_like: np.ndarray, dist: np.ndarray, tolerance: float
) -> np.ndarray:
    """Background-coloured pockets cut off from the flood only by a thin ridge of
    nearly-background pixels (JPEG ringing along an outline) are background too.

    A white face behind a real outline stays: the outline is far from the
    background colour, and big pockets are never absorbed this way.
    """
    pockets = bg_like & ~flooded
    if not pockets.any() or not flooded.any():
        return flooded
    ridge = (dist <= max(POCKET_RIDGE * tolerance, POCKET_RIDGE_MIN)) & regions.dilate(flooded, POCKET_REACH)
    reached = regions.border_connected(flooded | ridge | pockets)
    labels, found = regions.label(pockets, connectivity=4)
    if not found:
        return flooded
    hit = np.bincount(labels[reached & pockets], minlength=len(found) + 1) > 0
    cap = max(64.0, POCKET_MAX * float((~flooded).sum()))
    area = np.array([0] + [reg.area for reg in found])
    absorb = hit & (area <= cap)
    absorb[0] = False
    if not absorb.any():
        return flooded
    log.debug("plain background: absorbed %d pockets", int(absorb.sum()))
    return flooded | absorb[labels]


def _restore_leaks(flooded: np.ndarray, sal: np.ndarray) -> np.ndarray:
    """Give back big flooded areas the AI clearly sees as part of the character.

    A gap in an outline lets the fill leak into a same-coloured face; such a
    region is mostly surrounded by the character and the AI marks it as subject.
    """
    h, w = flooded.shape
    leak = flooded & (sal >= 0.6)
    if not leak.any():
        return flooded
    r = max(2, round(0.004 * max(h, w)))
    core = regions.dilate(regions.erode(leak, r), r) & leak  # drop thin slivers along edges
    if not core.any():
        return flooded
    labels, found = regions.label(core)
    min_area = max(0.002 * h * w, 0.02 * float((~flooded).sum()))
    restore = np.zeros_like(flooded)
    for reg in found:
        if reg.area < min_area:
            continue
        x0, y0, x1, y1 = reg.bbox
        ya, yb, xa, xb = max(y0 - 3, 0), min(y1 + 4, h), max(x0 - 3, 0), min(x1 + 4, w)
        comp = labels[ya:yb, xa:xb] == reg.label
        ring = regions.dilate(comp, 2) & ~comp
        if not ring.any():
            continue
        enclosed = float((~flooded[ya:yb, xa:xb][ring]).mean())
        if enclosed >= 0.6:
            restore[ya:yb, xa:xb] |= comp
    if restore.any():
        restore = regions.dilate(restore, r) & leak  # win back what the opening trimmed
        log.debug("plain background: restored %d leaked pixels", int(restore.sum()))
        flooded = flooded & ~restore
    return flooded


def _drop_enclosed_background(flooded: np.ndarray, bg_like: np.ndarray, sal: np.ndarray) -> np.ndarray:
    """Also clear enclosed background-coloured areas the AI is sure are background
    (the gap inside a looped arm). A white face on white stays: the AI sees it as subject."""
    holes = bg_like & ~flooded
    if not holes.any():
        return flooded
    h, w = flooded.shape
    labels, found = regions.label(holes, connectivity=4)
    if not found:
        return flooded
    count = np.bincount(labels.ravel(), minlength=len(found) + 1)
    total = np.bincount(labels.ravel(), weights=sal.ravel(), minlength=len(found) + 1)
    mean_sal = total / np.maximum(count, 1)
    min_area = max(16.0, 0.0005 * h * w)
    clear = np.zeros(len(found) + 1, dtype=bool)
    for reg in found:
        if reg.area >= min_area and mean_sal[reg.label] < 0.15:
            clear[reg.label] = True
    if not clear.any():
        return flooded
    return flooded | clear[labels]


def _unmix_edges(
    rgb: np.ndarray,
    dist: np.ndarray,
    flooded: np.ndarray,
    bg: np.ndarray,
    tolerance: float,
    noise: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha (float32, 1 = character) and colours with the background (HxWx3
    float32, the background colour at every pixel) un-mixed.

    Walking in from the flooded background, each edge pixel P is explained as
    a mix of the background colour B and a purer nearby character colour Q:
    alpha = projection of P-B onto Q-B. When Q is itself a mix (JPEG ringing
    makes chains of nearly-background pixels), the explanations are chained:
    alpha multiplies along the chain and the colour comes from its end, so
    a whitish ripple next to a dark outline becomes a faint dark pixel instead
    of an opaque white one. The walk only goes "uphill" (away from B) and
    stops at solid pixels, so it never crosses an outline into a same-coloured
    face behind it.
    """
    h, w = dist.shape
    alpha = (~flooded).astype(np.float32)
    fg = ~flooded
    if not fg.any() or not flooded.any():
        return alpha, rgb
    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    margin = EDGE_STEPS + EDGE_RADIUS + 2
    y0, y1 = max(int(rows[0]) - margin, 0), min(int(rows[-1]) + margin + 1, h)
    x0, x1 = max(int(cols[0]) - margin, 0), min(int(cols[-1]) + margin + 1, w)
    fg_c = fg[y0:y1, x0:x1]
    dist_c = dist[y0:y1, x0:x1]
    rgb_c = rgb[y0:y1, x0:x1]
    hc, wc = fg_c.shape

    eligible = fg_c & (dist_c > tolerance)
    frontier = eligible & _next_to(~fg_c)
    visited = frontier.copy()
    rad = EDGE_RADIUS
    rgb_pad = np.pad(rgb_c, ((rad, rad), (rad, rad), (0, 0)), mode="edge")
    fg_pad = np.pad(fg_c, rad, constant_values=False)
    bg_c = bg[y0:y1, x0:x1].reshape(-1, 3)
    uphill_slack = max(4.0, 2.0 * noise)
    ringing = _ringing_limit(tolerance)

    # Per crop pixel (flat): relative coverage, the neighbour that explains it
    # (-1: solid, or its own colour), that neighbour's colour, own-colour fade.
    rel = np.ones(hc * wc, dtype=np.float32)
    link = np.full(hc * wc, -1, dtype=np.int64)
    end = rgb_c.reshape(-1, 3).astype(np.float32)
    fade = np.ones(hc * wc, dtype=np.float32)
    done: list[np.ndarray] = []
    for step in range(EDGE_STEPS + EDGE_EXTRA_STEPS):
        ys, xs = np.nonzero(frontier)
        if ys.size == 0:
            break
        pix = rgb_c[ys, xs].astype(np.float32)
        bg_here = bg_c[ys * wc + xs]
        a, pure, nb_y, nb_x = _line_alpha(pix, ys, xs, rgb_pad, fg_pad, bg_here, tolerance, noise)
        mixed = a < SOLID
        if not mixed.any():
            break
        idx = (ys * wc + xs)[mixed]
        linked = nb_y[mixed] >= 0
        rel[idx] = np.where(linked, a[mixed], 1.0)
        fade[idx] = np.where(linked, 1.0, a[mixed])
        link[idx] = np.where(linked, nb_y[mixed] * wc + nb_x[mixed], -1)
        end[idx] = pure[mixed]
        done.append(idx)
        # Explaining neighbours that are mixes themselves get explained next.
        targets = np.zeros(hc * wc, dtype=bool)
        targets[link[idx][linked]] = True
        targets = targets.reshape(hc, wc) & eligible & ~visited & (dist_c <= ringing)
        if step + 1 < EDGE_STEPS:
            front_dist = np.full(dist_c.shape, np.inf, dtype=np.float32)
            front_dist[ys[mixed], xs[mixed]] = dist_c[ys[mixed], xs[mixed]]
            frontier = (eligible & ~visited & (dist_c >= _min4(front_dist) - uphill_slack)) | targets
        else:
            frontier = targets
        visited |= frontier
    if not done:
        return alpha, rgb

    idx = np.concatenate(done)
    geo, end_c, fade_c = _follow_chains(idx, rel, link, end, fade)
    pix = rgb_c.reshape(-1, 3)[idx].astype(np.float32)
    restored = pix + (1.0 - geo)[:, None] * (end_c - bg_c[idx])
    alpha_c = alpha[y0:y1, x0:x1].reshape(-1)  # a copy for non-contiguous crops
    alpha_c[idx] = geo * fade_c
    alpha[y0:y1, x0:x1] = alpha_c.reshape(hc, wc)
    out = rgb.copy()
    out_c = out[y0:y1, x0:x1].reshape(-1, 3)
    out_c[idx] = np.clip(restored + 0.5, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1] = out_c.reshape(hc, wc, 3)
    return alpha, out


def _follow_chains(
    idx: np.ndarray, rel: np.ndarray, link: np.ndarray, end: np.ndarray, fade: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose the explanation chains of the pixels ``idx``.

    Returns per pixel: coverage along the chain, the colour at its end and the
    fade of its end. Links always point to strictly purer pixels, so chains
    have no cycles; pointer jumping resolves them in a few rounds.
    """
    geo = rel.copy()
    end = end.copy()
    fade = fade.copy()
    nxt = link.copy()
    for _ in range(32):
        active = idx[nxt[idx] >= 0]
        if active.size == 0:
            break
        target = nxt[active]
        geo[active] = geo[active] * geo[target]
        end[active] = end[target]
        fade[active] = fade[target]
        nxt[active] = nxt[target]
    return geo[idx], end[idx], fade[idx]


def _line_alpha(
    pix: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    rgb_pad: np.ndarray,
    fg_pad: np.ndarray,
    bg: np.ndarray,
    tolerance: float,
    noise: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per pixel: coverage relative to the purest neighbour whose colour line
    through the background explains the pixel, that neighbour's colour and
    position (-1 when the pixel is best explained as its own colour, with a
    fade-out near the background colour as its coverage).

    When no purer neighbour lies on such a line (JPEG shifts edge colours off
    it, chroma subsampling most of all), the purer neighbour that fits best
    still explains a nearly-background pixel better than the pixel itself does.
    """
    rad = EDGE_RADIUS
    n = pix.shape[0]
    u = pix - bg
    uu = np.einsum("ij,ij->i", u, u)
    u_len = np.sqrt(uu)
    fit_tol = np.maximum(max(8.0, 3.0 * noise), 0.12 * u_len)
    fit_tol2 = fit_tol * fit_tol
    # A usable neighbour must be clearly purer than the pixel: a noisy twin that
    # is a hair purer would "explain" the pixel as solid.
    best_len = u_len + max(4.0, noise)
    best_a = np.full(n, -1.0, dtype=np.float32)
    best_color = pix.copy()
    best_dy = np.zeros(n, dtype=np.int64)
    best_dx = np.zeros(n, dtype=np.int64)
    # Second tier: the clearly purer neighbour closest to the line.
    near_off = np.full(n, np.inf, dtype=np.float32)
    near_a = np.full(n, -1.0, dtype=np.float32)
    near_color = pix.copy()
    near_dy = np.zeros(n, dtype=np.int64)
    near_dx = np.zeros(n, dtype=np.int64)
    purer_by = u_len + max(tolerance, 2.0 * noise)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if dy == 0 and dx == 0:
                continue
            qy, qx = ys + (rad + dy), xs + (rad + dx)
            ok = fg_pad[qy, qx]
            if not ok.any():
                continue
            color = rgb_pad[qy, qx].astype(np.float32)
            v = color - bg
            vv = np.einsum("ij,ij->i", v, v)
            uv = np.einsum("ij,ij->i", u, v)
            v_len = np.sqrt(vv)
            off_line2 = uu - uv * uv / np.maximum(vv, 1e-6)
            usable = ok & (uv > 0)
            better = usable & (v_len > best_len) & (off_line2 <= fit_tol2)
            if better.any():
                best_len[better] = v_len[better]
                best_a[better] = uv[better] / vv[better]
                best_color[better] = color[better]
                best_dy[better] = dy
                best_dx[better] = dx
            closer = usable & (v_len >= purer_by) & (off_line2 < near_off)
            if closer.any():
                near_off[closer] = off_line2[closer]
                near_a[closer] = uv[closer] / vv[closer]
                near_color[closer] = color[closer]
                near_dy[closer] = dy
                near_dx[closer] = dx
    found = best_a >= 0
    # Only for pixels close to the background colour (what ringing produces),
    # and only when the line still roughly explains them (within 45 degrees).
    ringing = u_len <= _ringing_limit(tolerance)
    fallback = ~found & (near_a >= 0) & ringing & (near_off <= 0.5 * uu)
    best_a[fallback] = near_a[fallback]
    best_color[fallback] = near_color[fallback]
    best_dy[fallback] = near_dy[fallback]
    best_dx[fallback] = near_dx[fallback]
    found |= fallback
    # Nothing purer nearby: the pixel is its own colour. Close to the
    # background colour that is most likely noise, so fade it out.
    own = np.clip((u_len - tolerance) / (2.0 * tolerance), 0.0, 1.0)
    a = np.where(found, np.clip(best_a, 0.0, 1.0), own).astype(np.float32)
    nb_y = np.where(found, ys + best_dy, -1)
    nb_x = np.where(found, xs + best_dx, -1)
    return a, best_color, nb_y, nb_x


def _ringing_limit(tolerance: float) -> float:
    return max(RINGING_SPAN * tolerance, RINGING_SPAN_MIN)


def _next_to(mask: np.ndarray) -> np.ndarray:
    """Pixels with a 4-neighbour in ``mask``."""
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _min4(values: np.ndarray) -> np.ndarray:
    """Minimum over each pixel's 4-neighbours."""
    out = np.full_like(values, np.inf)
    np.minimum(out[1:], values[:-1], out=out[1:])
    np.minimum(out[:-1], values[1:], out=out[:-1])
    np.minimum(out[:, 1:], values[:, :-1], out=out[:, 1:])
    np.minimum(out[:, :-1], values[:, 1:], out=out[:, :-1])
    return out


# --------------------------------------------------------------------------- route 3


def _route_ai(picture: _Picture, saliency: _Saliency) -> CutoutResult | None:
    sal = saliency.small()
    if sal is None:
        return None
    undecided = _undecided(sal)
    if not saliency.confident or undecided:
        # The model sees no subject (noise, a texture, or a subject that fills
        # the whole frame), or only a vague haze. Start from the whole picture
        # so the touch-up editor has something to work with; the verdict will
        # say "too-much".
        log.info(
            "AI cut-out: no clear subject (model peak %.3f, undecided %s)", saliency.peak, undecided
        )
        alpha = np.full((picture.h, picture.w), 255, dtype=np.uint8)
        return _finish(picture, alpha, picture.rgb, "ai")
    alpha_small = _ai_alpha(sal, picture.small_rgb)
    alpha = _resize_float(alpha_small, picture.w, picture.h)
    alpha8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgb = _decontaminate(picture.rgb, alpha8)
    return _finish(picture, alpha8, rgb, "ai")


def _undecided(sal: np.ndarray) -> bool:
    """True when the saliency map is mostly haze rather than a clear shape.

    For a real subject only a thin rim is uncertain (measured: at most ~12 %
    of the subject's area, hair and busy photos included); textures and
    pictures without a subject give a haze as big as the "subject" itself.
    """
    sure = int(np.count_nonzero(sal >= 0.5))
    unsure = int(np.count_nonzero((sal > 0.2) & (sal < 0.8)))
    return unsure > UNDECIDED * max(sure, 1)


def _ai_alpha(sal: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Soft saliency -> clean alpha (float 0..1) at analysis size."""
    hard = sal >= 0.5
    if not hard.any():
        return np.zeros_like(sal)
    main = _keep_subject(hard, sal)
    solid = _fill_ai_holes(_repair_creases(main, sal, rgb), sal)
    zone = regions.dilate(solid, 2)  # soft fringe around the kept parts only
    soft = np.where(zone, sal, 0.0).astype(np.float32)
    soft[solid & ~main] = 1.0  # filled holes and creases are solid
    alpha = np.zeros_like(sal, dtype=np.float32)
    # Everything outside the zone ends up 0: filter only its neighbourhood.
    radius = 4
    h, w = sal.shape
    rows, cols = np.flatnonzero(zone.any(axis=1)), np.flatnonzero(zone.any(axis=0))
    m = 2 * radius + 2
    y0, y1 = max(int(rows[0]) - m, 0), min(int(rows[-1]) + m + 1, h)
    x0, x1 = max(int(cols[0]) - m, 0), min(int(cols[-1]) + m + 1, w)
    crop = (slice(y0, y1), slice(x0, x1))
    refined = _guided_filter(_guide(rgb[crop], main[crop]), soft[crop], radius=radius, eps=2e-3)
    alpha[crop] = _smoothstep(AI_LOW, AI_HIGH, refined) * zone[crop]
    return alpha


def _keep_subject(hard: np.ndarray, sal: np.ndarray) -> np.ndarray:
    """The main subject: the biggest piece, pieces at least SUBJECT_RATIO of it,
    and smaller pieces the model is sure about right next to what is kept
    (an arm or a foot cut off by an outline the model saw as background)."""
    labels, found = regions.label(hard)
    if not found:
        return hard
    n = len(found) + 1
    area = np.zeros(n)
    area[1:] = [reg.area for reg in found]
    biggest = area.max()
    keep = area >= SUBJECT_RATIO * biggest
    keep[0] = False
    candidates = (area >= SUBJECT_PART_MIN * biggest) & ~keep
    candidates[0] = False
    if candidates.any():
        mean_sal = np.bincount(labels.ravel(), weights=sal.ravel(), minlength=n) / np.maximum(area, 1)
        candidates &= mean_sal >= SUBJECT_PART_SALIENCY
        gap = max(3, round(SUBJECT_PART_GAP * max(hard.shape)))
        for _ in range(2):  # twice: a foot next to a kept leg next to the body
            if not candidates.any():
                break
            near = np.unique(labels[regions.dilate(keep[labels], gap)])
            joining = np.zeros(n, dtype=bool)
            joining[near] = True
            joining &= candidates
            keep |= joining
            candidates &= ~joining
    return keep[labels]


def _repair_creases(main: np.ndarray, sal: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Close narrow slits the model left in the subject.

    u2netp is unsure in shaded creases (where an arm meets the body) and cuts
    a slit there. A real gap (under that arm, inside a mug handle) looks the
    same to the model, so colour decides: a slit pixel is kept when it looks
    more like the subject right next to it than like the background there.
    """
    h, w = main.shape
    r = max(3, round(CREASE_WIDTH * max(h, w)))
    closed = regions.erode(regions.dilate(main, r), r)
    ys, xs = np.nonzero(closed & ~main & (sal >= CREASE_MIN_SALIENCY))
    if ys.size == 0:
        return main
    reach, step = 2 * r, max(2, r // 2)
    to_subject = _nearest_color_distance(rgb, sal >= 0.9, ys, xs, reach, step)
    to_background = _nearest_color_distance(rgb, sal <= 0.05, ys, xs, reach, step)
    accept = to_subject < to_background
    if not accept.any():
        return main
    out = main.copy()
    out[ys[accept], xs[accept]] = True
    log.debug("AI cut-out: closed %d crease pixels", int(accept.sum()))
    return out


def _nearest_color_distance(
    rgb: np.ndarray, reference: np.ndarray, ys: np.ndarray, xs: np.ndarray, reach: int, step: int
) -> np.ndarray:
    """Per (ys, xs): colour distance to the most similar reference pixel within
    ``reach`` (sampled every ``step`` px); inf when there is none."""
    rgb_pad = np.pad(rgb, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    ref_pad = np.pad(reference, reach, constant_values=False)
    pix = rgb[ys, xs].astype(np.float32)
    best = np.full(ys.size, np.inf, dtype=np.float32)
    for dy in range(-reach, reach + 1, step):
        for dx in range(-reach, reach + 1, step):
            qy, qx = ys + (reach + dy), xs + (reach + dx)
            ok = ref_pad[qy, qx]
            if not ok.any():
                continue
            diff = rgb_pad[qy, qx].astype(np.float32) - pix
            dist = np.einsum("ij,ij->i", diff, diff)
            np.minimum(best, np.where(ok, dist, np.inf), out=best)
    return np.sqrt(best)


def _fill_ai_holes(main: np.ndarray, sal: np.ndarray) -> np.ndarray:
    """Fill small holes; keep big, confidently empty ones (between a mug and its handle)."""
    holes = regions.fill_holes(main) & ~main
    if not holes.any():
        return main
    labels, found = regions.label(holes, connectivity=4)
    area = float(main.sum())
    count = np.bincount(labels.ravel(), minlength=len(found) + 1)
    total = np.bincount(labels.ravel(), weights=sal.ravel(), minlength=len(found) + 1)
    mean_sal = total / np.maximum(count, 1)
    fill = np.zeros(len(found) + 1, dtype=bool)
    for reg in found:
        tiny = reg.area <= max(16.0, 0.002 * area)
        unsure = reg.area <= 0.03 * area and mean_sal[reg.label] >= 0.15
        fill[reg.label] = tiny or unsure
    return main | fill[labels]


def _guide(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Grey guide image (0..1) along the colour direction that best separates
    the subject's edge colours from the background's next to it."""
    rgbf = rgb.astype(np.float32)
    inner = mask & ~regions.erode(mask, 3)
    outer = regions.dilate(mask, 3) & ~mask
    direction = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if inner.any() and outer.any():
        diff = rgbf[inner].mean(axis=0) - rgbf[outer].mean(axis=0)
        norm = float(np.linalg.norm(diff))
        if norm >= 12.0:
            direction = (diff / norm).astype(np.float32)
    g = rgbf @ direction
    lo, hi = float(g.min()), float(g.max())
    return (g - lo) / max(hi - lo, 1e-6)


def _box_sum(x: np.ndarray, r: int, dtype: type = np.float64) -> np.ndarray:
    """Sum over a (2r+1)^2 window, clipped at the edges (separable running sums)."""
    out = np.asarray(x, dtype=dtype)
    for axis in (0, 1):
        n = out.shape[axis]
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)  # one extra leading zero: csum[i] = sum of the first i
        csum = np.cumsum(np.pad(out, pad), axis=axis, dtype=dtype)
        hi = [slice(None), slice(None)]
        lo = [slice(None), slice(None)]
        hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
        lo[axis] = slice(0, n)
        out = csum[tuple(hi)] - csum[tuple(lo)]
    return out


def _box_mean(x: np.ndarray, r: int, dtype: type = np.float64) -> np.ndarray:
    """Mean over a (2r+1)^2 window clipped at the edges."""
    h, w = x.shape
    rows = _box_sum(np.ones((h, 1), dtype=dtype), r, dtype)
    cols = _box_sum(np.ones((1, w), dtype=dtype), r, dtype)
    return _box_sum(x, r, dtype) / (rows * cols)


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He et al.'s guided filter: smooths ``src`` while snapping its edges to
    edges in ``guide``. Used to sharpen the 320 px saliency at full detail."""
    mean_i = _box_mean(guide, radius)
    mean_p = _box_mean(src, radius)
    cov_ip = _box_mean(guide * src, radius) - mean_i * mean_p
    var_i = _box_mean(guide * guide, radius) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return (_box_mean(a, radius) * guide + _box_mean(b, radius)).astype(np.float32)


def _decontaminate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Pull colour in from fully opaque neighbours into the soft edge, so the old
    background does not glow around the subject on another desktop colour."""
    band = (alpha > 0) & (alpha < 242)
    if not band.any():
        return rgb
    h, w = alpha.shape
    rows = np.flatnonzero(band.any(axis=1))
    cols = np.flatnonzero(band.any(axis=0))
    m = 8
    y0, y1 = max(int(rows[0]) - m, 0), min(int(rows[-1]) + m + 1, h)
    x0, x1 = max(int(cols[0]) - m, 0), min(int(cols[-1]) + m + 1, w)
    rgb_c = rgb[y0:y1, x0:x1]
    alpha_c = alpha[y0:y1, x0:x1]
    known = alpha_c >= 242
    if not known.any():
        return rgb
    ys, xs = np.nonzero(band[y0:y1, x0:x1])
    # Nearest opaque colours first; a wider look only where there are none.
    pulled, found = _pull_colors(rgb_c, known, 2, ys, xs)
    if not found.all():
        far = ~found
        pulled[far], found[far] = _pull_colors(rgb_c, known, 7, ys[far], xs[far])
    a = alpha_c[ys, xs].astype(np.float32) / 255.0
    keep_own = _smoothstep(0.5, 0.95, a)[:, None]
    pix = rgb_c[ys, xs].astype(np.float32)
    mixed = np.where(found[:, None], keep_own * pix + (1.0 - keep_own) * pulled, pix)
    out = rgb.copy()
    out[y0 + ys, x0 + xs] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


def _pull_colors(
    rgb: np.ndarray, known: np.ndarray, radius: int, ys: np.ndarray, xs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean colour of the known pixels in the (2r+1)^2 window around each
    (ys, xs), and whether the window had enough of them.

    A normalised box filter done by Pillow's C box blur on 8 bits: colour
    times "known" in RGB and "known" in A, then colour = RGB / A. Pillow blurs
    the four channels independently, so this is exact up to rounding, which
    stays small while at least a few percent of the window is known.
    """
    k = known.astype(np.uint8)
    premult = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    np.multiply(rgb, k[:, :, np.newaxis], out=premult[:, :, :3])
    np.multiply(k, 255, out=premult[:, :, 3])
    blurred = np.asarray(Image.fromarray(premult, "RGBA").filter(ImageFilter.BoxBlur(radius)))
    picked = blurred[ys, xs].astype(np.float32)
    weight = picked[:, 3]
    found = weight >= 8.0
    colors = picked[:, :3] * (255.0 / np.maximum(weight, 1.0))[:, np.newaxis]
    return np.clip(colors, 0.0, 255.0), found


# --------------------------------------------------------------------------- finishing


def _finish(
    picture: _Picture,
    alpha: np.ndarray,
    rgb: np.ndarray,
    method: str,
    *,
    speck_ratio: float = 0.002,
    speck_min: int = 16,
) -> CutoutResult:
    """Combine with the picture's own alpha, clear haze and specks, judge the result."""
    if picture.has_alpha and method != "transparency":
        alpha = ((alpha.astype(np.uint16) * picture.alpha + 127) // 255).astype(np.uint8)
    alpha = np.where(alpha < ALPHA_FLOOR, 0, alpha).astype(np.uint8)
    alpha = _drop_specks(alpha, speck_ratio, speck_min)
    kept, looks_ok, problem = _verdict(alpha, method)
    image = Image.fromarray(np.dstack([rgb, alpha]))
    return CutoutResult(image, alpha, method, kept, looks_ok, problem)


def _drop_specks(alpha: np.ndarray, ratio: float, minimum: int) -> np.ndarray:
    """Clear visible pieces much smaller than the main one (dust, noise, watermarks)."""
    on = alpha > 0
    if not on.any():
        return alpha
    labels, found = regions.label(on)
    if len(found) <= 1:
        return alpha
    areas = np.array([0] + [reg.area for reg in found])
    limit = max(float(minimum), ratio * float(areas.max()))
    small = areas < limit
    small[0] = False
    if not small.any():
        return alpha
    out = alpha.copy()
    out[small[labels]] = 0
    return out


def _verdict(alpha: np.ndarray, method: str) -> tuple[float, bool, str | None]:
    opaque = alpha >= 128
    total = int(opaque.sum())
    kept = total / max(opaque.size, 1)
    least = TOO_LITTLE_OWN_ALPHA if method == "transparency" else TOO_LITTLE
    if kept < least or total < 16:
        return kept, False, "too-little"
    if kept > TOO_MUCH:
        return kept, False, "too-much"
    # Touching the bottom edge is normal (a photo cut off at the feet); covering
    # the top or the sides means the background never came off.
    top, left, right = opaque[0].mean(), opaque[:, 0].mean(), opaque[:, -1].mean()
    if max(top, left, right) > 0.8 or (top + left + right) / 3.0 > 0.5:
        return kept, False, "too-much"
    if method == "fallback":
        # Without the AI nothing vouches for what the colour fill kept, so a
        # cut-out still spread along the picture's edges is most likely
        # background (a table, a floor, a wall) that did not come off.
        h, w = opaque.shape
        sides = int(opaque[0].sum() + opaque[:, 0].sum() + opaque[:, -1].sum())
        ring = sides + int(opaque[-1].sum())
        if sides > FALLBACK_SIDES * (w + 2 * h) or ring > FALLBACK_RING * (2 * w + 2 * h):
            return kept, False, "too-much"
    _, found = regions.label(opaque)
    if max(reg.area for reg in found) < SCATTERED * total:
        return kept, False, "scattered"
    return kept, True, None


# --------------------------------------------------------------------------- helpers


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resize_float(values: np.ndarray, width: int, height: int) -> np.ndarray:
    """Smoothly resize a float map (bicubic), clipped to 0..1."""
    if values.shape == (height, width):
        return values.astype(np.float32)
    small = Image.fromarray(np.ascontiguousarray(values, dtype=np.float32))  # mode "F"
    big = small.resize((width, height), Image.Resampling.BICUBIC)
    return np.clip(np.asarray(big, dtype=np.float32), 0.0, 1.0)
