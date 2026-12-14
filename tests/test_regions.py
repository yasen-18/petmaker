"""imaging.regions: connected components and morphology, checked against brute force."""
from __future__ import annotations

import _env  # noqa: F401  (sys.path, offscreen Qt, temp PETMAKER_HOME)

import time
import unittest
from collections import deque

import numpy as np

from imaging import regions

_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_N8 = _N4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def brute_label(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    """Plain BFS labelling in raster order of each region's first pixel."""
    h, w = mask.shape
    steps = _N8 if connectivity == 8 else _N4
    labels = np.zeros((h, w), dtype=np.int32)
    count = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x]:
                continue
            count += 1
            labels[y, x] = count
            queue = deque([(y, x)])
            while queue:
                cy, cx = queue.popleft()
                for dy, dx in steps:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = count
                        queue.append((ny, nx))
    return labels, count


def brute_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask)
    for y in range(h):
        for x in range(w):
            out[y, x] = mask[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].any()
    return out


def random_masks(seed: int, count: int):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        h, w = int(rng.integers(1, 24)), int(rng.integers(1, 24))
        density = float(rng.uniform(0.05, 0.85))
        yield rng.random((h, w)) < density


class LabelTests(unittest.TestCase):
    def test_matches_brute_force(self) -> None:
        for connectivity in (4, 8):
            for i, mask in enumerate(random_masks(seed=connectivity, count=400)):
                with self.subTest(connectivity=connectivity, case=i, shape=mask.shape):
                    labels, found = regions.label(mask, connectivity=connectivity)
                    expected, count = brute_label(mask, connectivity)
                    self.assertEqual(labels.dtype, np.int32)
                    self.assertEqual(len(found), count)
                    # Both number regions in raster order, so labels must agree exactly.
                    np.testing.assert_array_equal(labels, expected)

    def test_region_stats(self) -> None:
        h_w_border = lambda m, ys, xs: (  # noqa: E731
            ys.min() == 0 or xs.min() == 0 or ys.max() == m.shape[0] - 1 or xs.max() == m.shape[1] - 1
        )
        for connectivity in (4, 8):
            for i, mask in enumerate(random_masks(seed=10 + connectivity, count=150)):
                labels, found = regions.label(mask, connectivity=connectivity)
                for reg in found:
                    with self.subTest(connectivity=connectivity, case=i, label=reg.label):
                        ys, xs = np.nonzero(labels == reg.label)
                        self.assertEqual(reg.area, ys.size)
                        self.assertEqual(reg.bbox, (xs.min(), ys.min(), xs.max(), ys.max()))
                        self.assertEqual(reg.touches_border, bool(h_w_border(mask, ys, xs)))

    def test_snake_merges_late(self) -> None:
        # A U-shape whose arms only join at the bottom: the union step must merge them.
        mask = np.zeros((6, 7), dtype=bool)
        mask[0:5, 1] = mask[0:5, 5] = True
        mask[5, 1:6] = True
        labels, found = regions.label(mask)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].area, int(mask.sum()))

    def test_diagonal_connectivity(self) -> None:
        mask = np.eye(5, dtype=bool)
        self.assertEqual(len(regions.label(mask, connectivity=8)[1]), 1)
        self.assertEqual(len(regions.label(mask, connectivity=4)[1]), 5)

    def test_empty_and_full(self) -> None:
        labels, found = regions.label(np.zeros((4, 5), dtype=bool))
        self.assertEqual(found, [])
        self.assertFalse(labels.any())
        labels, found = regions.label(np.ones((4, 5), dtype=bool))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].bbox, (0, 0, 4, 3))
        self.assertTrue(found[0].touches_border)
        labels, found = regions.label(np.zeros((0, 3), dtype=bool))
        self.assertEqual(found, [])

    def test_accepts_non_bool(self) -> None:
        mask = np.array([[0, 3, 0], [0, 7, 0]], dtype=np.uint8)
        _, found = regions.label(mask)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].area, 2)


class SelectionTests(unittest.TestCase):
    def test_keep_largest_remove_specks_border_connected(self) -> None:
        for i, mask in enumerate(random_masks(seed=99, count=200)):
            expected, count = brute_label(mask, 8)
            areas = np.bincount(expected.ravel(), minlength=count + 1)
            with self.subTest(case=i):
                if count:
                    biggest = areas[1:].max()
                    keep = [lab for lab in range(1, count + 1) if areas[lab] >= 0.3 * biggest]
                    np.testing.assert_array_equal(
                        regions.keep_largest(mask, min_ratio=0.3), np.isin(expected, keep)
                    )
                big = [lab for lab in range(1, count + 1) if areas[lab] >= 3]
                np.testing.assert_array_equal(regions.remove_specks(mask, 3), np.isin(expected, big))

                exp4, count4 = brute_label(mask, 4)
                edge = set(exp4[0]) | set(exp4[-1]) | set(exp4[:, 0]) | set(exp4[:, -1])
                edge.discard(0)
                np.testing.assert_array_equal(
                    regions.border_connected(mask), np.isin(exp4, sorted(edge))
                )

    def test_keep_largest_empty(self) -> None:
        out = regions.keep_largest(np.zeros((3, 3), dtype=bool))
        self.assertFalse(out.any())

    def test_fill_holes(self) -> None:
        ring = np.zeros((9, 9), dtype=bool)
        ring[1:8, 1:8] = True
        ring[3:6, 3:6] = False  # 9-pixel hole
        ring[2, 2] = False  # 1-pixel hole
        filled = regions.fill_holes(ring)
        self.assertTrue(filled[1:8, 1:8].all())
        self.assertFalse(filled[0].any())
        small_only = regions.fill_holes(ring, max_area=4)
        self.assertTrue(small_only[2, 2])
        self.assertFalse(small_only[4, 4])

    def test_fill_holes_ignores_edge_regions(self) -> None:
        cup = np.zeros((6, 6), dtype=bool)
        cup[1:6, 1] = cup[1:6, 4] = True
        cup[5, 1:5] = True  # open at the top: not a hole
        np.testing.assert_array_equal(regions.fill_holes(cup), cup)

    def test_fill_holes_brute_force(self) -> None:
        for i, mask in enumerate(random_masks(seed=7, count=150)):
            off, count = brute_label(~mask, 4)
            edge = set(off[0]) | set(off[-1]) | set(off[:, 0]) | set(off[:, -1])
            holes = [lab for lab in range(1, count + 1) if lab not in edge]
            with self.subTest(case=i):
                np.testing.assert_array_equal(regions.fill_holes(mask), mask | np.isin(off, holes))


class MorphologyTests(unittest.TestCase):
    def test_dilate_erode_brute_force(self) -> None:
        for i, mask in enumerate(random_masks(seed=3, count=120)):
            for r in (1, 2, 3):
                with self.subTest(case=i, r=r):
                    np.testing.assert_array_equal(regions.dilate(mask, r), brute_dilate(mask, r))
                    expected_erode = ~brute_dilate(~mask, r)
                    np.testing.assert_array_equal(regions.erode(mask, r), expected_erode)

    def test_zero_radius_is_copy(self) -> None:
        mask = np.eye(4, dtype=bool)
        out = regions.dilate(mask, 0)
        np.testing.assert_array_equal(out, mask)
        self.assertIsNot(out, mask)


class SpeedTests(unittest.TestCase):
    def test_noisy_2048_is_fast(self) -> None:
        rng = np.random.default_rng(1)
        noisy = rng.random((2048, 2048)) < 0.5  # worst case: about a million runs
        regions.label(noisy[:64, :64])  # warm-up
        started = time.perf_counter()
        labels, found = regions.label(noisy, connectivity=8)
        elapsed = time.perf_counter() - started
        self.assertGreater(len(found), 1000)
        self.assertLess(elapsed, 1.0, f"labelling took {elapsed:.2f} s")

        started = time.perf_counter()
        regions.border_connected(noisy)
        regions.dilate(noisy, 3)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 1.0, f"border flood + dilate took {elapsed:.2f} s")


if __name__ == "__main__":
    unittest.main()
