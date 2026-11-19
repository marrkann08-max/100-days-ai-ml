import unittest

import numpy as np

from palette.core import delta_e, kmeans, lab_to_rgb, palette, posterise, rgb_to_lab, transfer
from palette.scenes import SCENES


class ColourTests(unittest.TestCase):
    def test_lab_round_trip(self):
        x = np.random.default_rng(0).random((500, 3))
        np.testing.assert_allclose(lab_to_rgb(rgb_to_lab(x)), x, atol=1e-9)

    def test_known_lab_values(self):
        np.testing.assert_allclose(rgb_to_lab(np.array([1.0, 1.0, 1.0])), [100, 0, 0], atol=0.01)
        np.testing.assert_allclose(rgb_to_lab(np.array([0.0, 0.0, 0.0])), [0, 0, 0], atol=0.01)
        np.testing.assert_allclose(rgb_to_lab(np.array([1.0, 0.0, 0.0])), [53.24, 80.09, 67.20], atol=0.05)


class KMeansTests(unittest.TestCase):
    def test_finds_obvious_clusters(self):
        rng = np.random.default_rng(1)
        centres = np.array([[0, 0], [10, 0], [0, 10]], float)
        x = np.vstack([c + rng.normal(0, 0.3, (100, 2)) for c in centres])
        found, labels, _ = kmeans(x, 3, seed=0)
        for c in centres:
            self.assertLess(np.linalg.norm(found - c, axis=1).min(), 0.2)
        self.assertEqual(len(set(labels[:100])), 1)

    def test_palette_of_two_colour_image(self):
        img = np.zeros((40, 40, 3))
        img[:, :10] = [1, 0, 0]
        img[:, 10:] = [0, 0, 1]
        colours, share = palette(img, 2)
        np.testing.assert_allclose(share, [0.75, 0.25], atol=0.03)
        np.testing.assert_allclose(colours[0], [0, 0, 1], atol=0.02)

    def test_more_colours_less_error(self):
        img = SCENES["forest"]()
        errs = [delta_e(posterise(img, palette(img, k)[0]), img) for k in (2, 4, 8)]
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_transfer_keeps_size_and_takes_on_new_colours(self):
        src, tgt = SCENES["sunset"](), SCENES["forest"]()
        colours, _ = palette(src, 6)
        out = transfer(tgt, colours)
        self.assertEqual(out.shape, tgt.shape)
        self.assertLess(delta_e(posterise(out, colours), out), delta_e(posterise(tgt, colours), tgt))


if __name__ == "__main__":
    unittest.main()
