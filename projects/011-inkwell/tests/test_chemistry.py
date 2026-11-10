import unittest

import numpy as np

from inkwell.chemistry import RECIPES, Dish, blobs, colourise, grow_many, laplacian


class ChemistryTests(unittest.TestCase):
    def test_laplacian_of_flat_field_is_zero(self):
        np.testing.assert_allclose(laplacian(np.full((8, 8), 0.7)), 0, atol=1e-12)

    def test_laplacian_of_single_spike(self):
        a = np.zeros((5, 5))
        a[2, 2] = 1
        lap = laplacian(a)
        self.assertEqual(lap[2, 2], -4)
        self.assertEqual(lap[1, 2] + lap[3, 2] + lap[2, 1] + lap[2, 3], 4)
        self.assertAlmostEqual(lap.sum(), 0)

    def test_blobs_counts_separate_patches(self):
        v = np.zeros((20, 20))
        v[2:5, 2:5] = 0.4
        v[10:12, 10:15] = 0.4
        v[15, 3] = 0.4
        self.assertEqual(blobs(v), (3, (9 + 10 + 1) / 400))

    def test_blob_cut_by_the_edge_counts_once(self):
        v = np.zeros((20, 20))
        v[5:8, 0:2] = 0.4
        v[5:8, 18:20] = 0.4       # the same spot, wrapped round the left/right edge
        v[0, 9], v[19, 9] = 0.4, 0.4   # and one wrapped round top/bottom
        self.assertEqual(blobs(v)[0], 2)

    def test_spots_and_holes_read_differently(self):
        def grow(recipe):
            d = Dish(128, recipe, seed=0)
            rng = np.random.default_rng(1)
            for _ in range(6):
                d.drop(*rng.integers(0, 128, 2), radius=5)
            d.step(5000)
            return blobs(d.v)
        mitosis, holes = grow(RECIPES[1]), grow(RECIPES[3])
        self.assertGreater(mitosis[0], 30)        # many separate cells
        self.assertEqual(holes[0], 1)             # one connected sheet
        self.assertGreater(holes[1], 3 * mitosis[1])

    def test_empty_dish_stays_empty(self):
        d = Dish(32)
        d.step(200)
        np.testing.assert_allclose(d.u, 1)
        np.testing.assert_allclose(d.v, 0)

    def test_drop_wraps_around_edges(self):
        d = Dish(32)
        d.drop(0, 0, radius=3)
        self.assertGreater(d.v[31, 31], 0)
        self.assertGreater(d.v[0, 0], 0)

    def test_mitosis_spots_divide(self):
        r = next(r for r in RECIPES if r.name == "mitosis")
        start = grow_many([r.feed], [r.kill], size=96, steps=0, seed=1)[0]
        later = grow_many([r.feed], [r.kill], size=96, steps=4000, seed=1)[0]
        self.assertGreater(count_blobs(later > 0.2), 3 * count_blobs(start > 0.2))

    def test_coral_spreads(self):
        d = Dish(96, RECIPES[0], seed=1)
        d.drop(48, 48, radius=6)
        start = (d.v > 0.1).mean()
        d.step(3000)
        self.assertGreater((d.v > 0.1).mean(), 4 * start)

    def test_values_stay_in_range(self):
        d = Dish(48, RECIPES[3], seed=2)
        for x in range(0, 48, 8):
            d.drop(x, x)
        d.step(500)
        self.assertTrue((d.u >= 0).all() and (d.u <= 1).all())
        self.assertTrue((d.v >= 0).all() and (d.v <= 1).all())

    def test_colourise_shape(self):
        img = colourise(np.linspace(0, 0.5, 20).reshape(4, 5), "reef")
        self.assertEqual(img.shape, (4, 5, 3))
        self.assertEqual(img.dtype, np.uint8)


def count_blobs(mask):
    """Number of 4-connected regions (with wrapping) in a boolean mask."""
    seen = np.zeros_like(mask)
    n, (h, w) = 0, mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy + 1) % h, cx), ((cy - 1) % h, cx), (cy, (cx + 1) % w), (cy, (cx - 1) % w):
                if mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return n


if __name__ == "__main__":
    unittest.main()
