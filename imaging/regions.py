"""Connected components and simple morphology for boolean masks (numpy only).

How labelling works without scipy: every row is split into runs of on-pixels
with one vectorised scan, runs that touch between neighbouring rows are found
with ``searchsorted``, and the runs are merged with a vectorised union-find
(hook roots onto smaller roots, then pointer-jump). The Python-level work is a
handful of merge rounds, never a loop over pixels or runs, so even a noisy
2048 x 2048 mask is labelled in a fraction of a second.

Labels are numbered 1..N in raster order of each region's first pixel.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Region:
    label: int
    area: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 inclusive
    touches_border: bool


@dataclass
class _Runs:
    """Horizontal runs of on-pixels in a row-padded flat grid (stride = w + 2)."""

    h: int
    w: int
    stride: int
    starts: np.ndarray  # flat index of the first on-pixel of each run
    ends: np.ndarray  # flat index one past the last on-pixel

    @property
    def rows(self) -> np.ndarray:
        return self.starts // self.stride

    @property
    def lengths(self) -> np.ndarray:
        return self.ends - self.starts


# --------------------------------------------------------------------------- core


def _as_bool(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {m.shape}")
    return m if m.dtype == bool else m != 0


def _check_connectivity(connectivity: int) -> int:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return connectivity


def _find_runs(mask: np.ndarray) -> _Runs:
    h, w = mask.shape
    stride = w + 2
    # One always-off column on each side of every row, so each run has a
    # start and an end inside its own row and transitions pair up in order.
    padded = np.zeros((h, stride), dtype=bool)
    padded[:, 1 : w + 1] = mask
    flat = padded.reshape(-1)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    return _Runs(h, w, stride, change[0::2], change[1::2])


def _compress(parent: np.ndarray) -> np.ndarray:
    """Pointer jumping until every node points straight at its root."""
    while True:
        grand = parent[parent]
        moving = grand != parent
        n_moving = int(np.count_nonzero(moving))
        if n_moving == 0:
            return grand
        parent = grand
        if n_moving * 8 < parent.size:
            break
    # Few nodes still move: finish on just those (cheaper than full passes).
    active = np.flatnonzero(moving)
    while active.size:
        step = parent[parent[active]]
        moved = step != parent[active]
        parent[active] = step
        active = active[moved]
    return parent


def _union(parent: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Merge the sets of each edge (a[i], b[i]); roots always hook onto smaller roots.

    ``parent`` must already be compressed (every node points at a root).
    Returns the final, compressed parent array.
    """
    while a.size:
        ra = parent[a]
        rb = parent[b]
        differ = ra != rb
        if not differ.any():
            break
        a, b, ra, rb = a[differ], b[differ], ra[differ], rb[differ]
        # Plain assignment: with duplicate targets an arbitrary smaller root
        # wins, which is still a valid merge; the rest happen next round.
        parent[np.maximum(ra, rb)] = np.minimum(ra, rb)
        parent = _compress(parent)
    return parent


def _run_components(runs: _Runs, connectivity: int) -> tuple[np.ndarray, int]:
    """Component index (0..n-1, raster order) of every run, and the component count."""
    n = runs.starts.size
    if n == 0:
        return np.zeros(0, dtype=np.intp), 0
    k = 1 if connectivity == 8 else 0
    starts, ends, stride = runs.starts, runs.ends, runs.stride
    # Runs of the row above that overlap run b (widened by k for diagonals)
    # form a contiguous index range [lo, hi) in the sorted run arrays. The
    # padding column guarantees the range never leaks into another row.
    lo = np.searchsorted(ends, starts - stride - k, side="right")
    hi = np.searchsorted(starts, ends - stride + k, side="left")
    counts = hi - lo
    parent = np.arange(n, dtype=np.intp)
    touching = counts > 0
    if touching.any():
        # First merge round without building edges: hook every run onto the
        # leftmost run it touches above. The remaining edges come next.
        parent[touching] = lo[touching]
        parent = _compress(parent)
        multi = counts > 1
        if multi.any():
            idx = np.flatnonzero(multi)
            extra = counts[idx] - 1
            b = np.repeat(idx, extra)
            first = np.cumsum(extra) - extra
            a = np.arange(b.size, dtype=np.intp) - np.repeat(first - lo[idx] - 1, extra)
            parent = _union(parent, a, b)
    is_root = parent == np.arange(n, dtype=np.intp)
    comp_of_root = np.cumsum(is_root) - 1
    return comp_of_root[parent], int(comp_of_root[-1] + 1)


def _component_areas(runs: _Runs, comp: np.ndarray, n_comp: int) -> np.ndarray:
    return np.bincount(comp, weights=runs.lengths, minlength=n_comp).astype(np.int64)


def _component_touches_border(runs: _Runs, comp: np.ndarray, n_comp: int) -> np.ndarray:
    rows = runs.rows
    col0 = runs.starts - rows * runs.stride - 1
    col1 = runs.ends - rows * runs.stride - 2
    on_edge = (rows == 0) | (rows == runs.h - 1) | (col0 == 0) | (col1 == runs.w - 1)
    return np.bincount(comp, weights=on_edge, minlength=n_comp) > 0


def _paint_runs(runs: _Runs, keep: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask made of the selected runs (all runs when keep is None)."""
    starts, ends = (runs.starts, runs.ends) if keep is None else (runs.starts[keep], runs.ends[keep])
    acc = np.zeros(runs.h * runs.stride, dtype=np.int8)
    acc[starts] = 1
    acc[ends] = -1  # a run end is never another run's start, so no clash
    np.cumsum(acc, dtype=np.int8, out=acc)
    return acc.reshape(runs.h, runs.stride)[:, 1 : runs.w + 1].astype(bool)


def _select_components(
    mask: np.ndarray, connectivity: int, choose
) -> np.ndarray:
    """Mask of the components for which ``choose(areas, touches_border)`` is True."""
    m = _as_bool(mask)
    if m.size == 0:
        return m.copy()
    runs = _find_runs(m)
    comp, n_comp = _run_components(runs, _check_connectivity(connectivity))
    if n_comp == 0:
        return np.zeros_like(m)
    areas = _component_areas(runs, comp, n_comp)
    touches = _component_touches_border(runs, comp, n_comp)
    chosen = np.asarray(choose(areas, touches), dtype=bool)
    return _paint_runs(runs, chosen[comp])


# --------------------------------------------------------------------------- public


def label(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, list[Region]]:
    """Label the connected on-regions. Returns (labels int32, regions); 0 = off."""
    m = _as_bool(mask)
    _check_connectivity(connectivity)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if m.size == 0:
        return labels, []
    runs = _find_runs(m)
    comp, n_comp = _run_components(runs, connectivity)
    if n_comp == 0:
        return labels, []

    values = (comp + 1).astype(np.int32)
    acc = np.zeros(h * runs.stride, dtype=np.int32)
    acc[runs.starts] = values
    acc[runs.ends] = -values
    np.cumsum(acc, dtype=np.int32, out=acc)
    labels[:] = acc.reshape(h, runs.stride)[:, 1 : w + 1]

    rows = runs.rows
    col0 = runs.starts - rows * runs.stride - 1
    col1 = runs.ends - rows * runs.stride - 2
    areas = _component_areas(runs, comp, n_comp)
    touches = _component_touches_border(runs, comp, n_comp)
    # Group the runs by component (stable, so each group stays in raster
    # order: its first run holds y0 and its last run holds y1).
    order = np.argsort(comp, kind="stable")
    group_size = np.bincount(comp, minlength=n_comp)
    group_start = np.cumsum(group_size) - group_size
    y0 = rows[order[group_start]]
    y1 = rows[order[group_start + group_size - 1]]
    x0 = np.minimum.reduceat(col0[order], group_start)
    x1 = np.maximum.reduceat(col1[order], group_start)

    regions = list(
        map(
            Region,
            range(1, n_comp + 1),
            areas.tolist(),
            zip(x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist()),
            touches.tolist(),
        )
    )
    return labels, regions


def keep_largest(mask: np.ndarray, min_ratio: float = 0.15, connectivity: int = 8) -> np.ndarray:
    """The largest region plus every region at least ``min_ratio`` of its area."""

    def choose(areas: np.ndarray, _touches: np.ndarray) -> np.ndarray:
        biggest = areas.max()
        keep = areas >= biggest * float(min_ratio)
        keep[int(np.argmax(areas))] = True
        return keep

    return _select_components(mask, connectivity, choose)


def remove_specks(mask: np.ndarray, min_area: int, connectivity: int = 8) -> np.ndarray:
    """Drop regions smaller than ``min_area`` pixels."""
    return _select_components(mask, connectivity, lambda areas, _t: areas >= int(min_area))


def fill_holes(mask: np.ndarray, max_area: int | None = None) -> np.ndarray:
    """Turn on enclosed off-regions (not touching the border), optionally only small ones.

    Holes are 4-connected, the natural complement of 8-connected regions, so a
    hole that leaks out through a diagonal gap is not a hole.
    """
    m = _as_bool(mask)
    if max_area is None:
        holes = _select_components(~m, 4, lambda _a, touches: ~touches)
    else:
        limit = int(max_area)
        holes = _select_components(~m, 4, lambda areas, touches: ~touches & (areas <= limit))
    return m | holes


def border_connected(mask: np.ndarray, connectivity: int = 4) -> np.ndarray:
    """On-pixels connected to the image edge.

    Defaults to 4-connectivity: a flood that may not squeeze through the
    diagonal gaps of a one-pixel outline.
    """
    return _select_components(mask, connectivity, lambda _a, touches: touches)


def _window_any(m: np.ndarray, r: int, axis: int) -> np.ndarray:
    """OR over a window of 2r+1 along ``axis``; the window is clipped at the edges."""
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    f = np.pad(m, pad)
    n = f.shape[axis]

    def cut(start: int, stop: int) -> tuple[slice, slice]:
        index = [slice(None), slice(None)]
        index[axis] = slice(start, stop)
        return tuple(index)  # type: ignore[return-value]

    window = 2 * r + 1
    span = 1  # invariant: f[i] = OR of the padded input over [i, i + span)
    while span * 2 <= window:
        f[cut(0, n - span)] |= f[cut(span, n)]
        span *= 2
    rest = window - span
    if rest:
        f[cut(0, n - rest)] |= f[cut(rest, n)]
    return f[cut(0, n - 2 * r)]


def dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Grow by ``r`` pixels (square neighbourhood)."""
    m = _as_bool(mask)
    r = int(r)
    if r <= 0 or m.size == 0:
        return m.copy()
    return _window_any(_window_any(m, r, 1), r, 0)


def erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Shrink by ``r`` pixels (square neighbourhood); the image edge does not erode."""
    m = _as_bool(mask)
    r = int(r)
    if r <= 0 or m.size == 0:
        return m.copy()
    return ~dilate(~m, r)
