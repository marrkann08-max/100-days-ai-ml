import unittest

import numpy as np

from inkwell.chemistry import RECIPES, Dish, colourise, grow_many, laplacian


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
