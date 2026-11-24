import unittest

import numpy as np

from glass.core import detail_map, flat_fill, initial_seeds, lloyd, stained_glass


class GlassTests(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((60, 60, 3))
        self.img[:, 30:] = [1.0, 0.5, 0.0]                  # a sharp vertical edge

    def test_detail_is_highest_at_the_edge(self):
        d = detail_map(self.img)
        self.assertGreater(d[:, 28:32].mean(), 3 * d[:, :10].mean())
        self.assertGreater(d.min(), 0)

    def test_weighted_seeds_crowd_the_edge(self):
        rng = np.random.default_rng(0)
        seeds = initial_seeds(detail_map(self.img), 200, rng)
        near = np.mean(np.abs(seeds[:, 0] - 30) < 6)
        self.assertGreater(near, 0.3)                       # 10% of the width holds over 30% of seeds

    def test_lloyd_moves_seeds_to_cell_centres(self):
        w = np.ones((40, 40))
        seeds, labels = lloyd(np.array([[5.0, 5.0], [6.0, 6.0]]), w, iters=30)
        self.assertEqual(labels.shape, (40, 40))
        self.assertAlmostEqual(np.bincount(labels.ravel()).min() / 1600, 0.5, delta=0.05)   # two equal halves

    def test_flat_fill_is_exact_with_matching_cells(self):
        labels = np.zeros((60, 60), int)
        labels[:, 30:] = 1
        np.testing.assert_allclose(flat_fill(self.img, labels, 2), self.img)

    def test_output_is_valid_image(self):
        out, labels = stained_glass(self.img, 80, lead_width=2)
        self.assertEqual(out.shape, self.img.shape)
        self.assertTrue((out >= 0).all() and (out <= 1).all())
        self.assertLessEqual(labels.max(), 79)


if __name__ == "__main__":
    unittest.main()
