import unittest

import numpy as np

from epicycle import fourier
from epicycle.shapes import SHAPES


class FourierTests(unittest.TestCase):
    def setUp(self):
        self.path = fourier.resample(SHAPES["heart"]() * 400, 256)

    def test_dft_matches_numpy_fft(self):
        z = self.path @ np.array([1.0, 1j])
        np.testing.assert_allclose(fourier.dft(self.path), np.fft.fft(z) / len(z), atol=1e-9)

    def test_all_circles_redraw_the_path_exactly(self):
        chain = fourier.circles(self.path)
        self.assertLess(fourier.error(self.path, chain), 1e-8)

    def test_more_circles_never_worse(self):
        errors = [fourier.error(self.path, fourier.circles(self.path, keep=k)) for k in (1, 4, 16, 64, 256)]
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertLess(errors[3], 0.02 * 400)

    def test_energy_kept_grows_to_one(self):
        kept = [fourier.energy_kept(self.path, fourier.circles(self.path, keep=k)) for k in (1, 4, 16, 64, 256)]
        self.assertEqual(kept, sorted(kept))
        self.assertAlmostEqual(kept[-1], 1.0, places=9)
        self.assertGreater(kept[2], 0.99)

    def test_energy_matches_parseval(self):
        z = self.path @ np.array([1.0, 1j])
        c = np.fft.fft(z) / len(z)
        expected = np.sum(np.abs(z - z.mean()) ** 2) / len(z)
        self.assertAlmostEqual(np.sum(np.abs(c[1:]) ** 2), expected, places=6)

    def test_svg_export_is_a_closed_path_inside_the_canvas(self):
        import re
        import xml.etree.ElementTree as ET
        svg = fourier.to_svg(fourier.circles(self.path, keep=12), n=100, size=500)
        root = ET.fromstring(svg)
        d = root.find("{http://www.w3.org/2000/svg}path").get("d")
        self.assertTrue(d.startswith("M ") and d.endswith(" Z"))
        nums = [float(v) for v in re.findall(r"-?\d+\.\d+", d)]
        self.assertEqual(len(nums), 200)
        self.assertTrue(all(0 <= v <= 500 for v in nums))

    def test_circles_sorted_biggest_first(self):
        radii = [c.radius for c in fourier.circles(self.path)]
        self.assertEqual(radii, sorted(radii, reverse=True))

    def test_last_tip_follows_the_reconstruction(self):
        chain = fourier.circles(self.path, keep=20)
        drawn = fourier.reconstruct(chain, 10)
        for i in range(10):
            tip = fourier.tips(chain, i / 10)[-1]
            self.assertAlmostEqual(tip.real, drawn[i, 0], places=9)
            self.assertAlmostEqual(tip.imag, drawn[i, 1], places=9)

    def test_resample_is_even_and_rejects_bad_paths(self):
        pts = fourier.resample(SHAPES["square"](), 40)
        steps = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
        np.testing.assert_allclose(steps, steps[0], rtol=1e-9)
        with self.assertRaises(ValueError):
            fourier.resample([[1, 1], [1, 1]])

    def test_every_builtin_shape_works(self):
        for name, make in SHAPES.items():
            with self.subTest(name):
                path = fourier.resample(make() * 300, 128)
                self.assertLess(fourier.error(path, fourier.circles(path, keep=64)), 15)


if __name__ == "__main__":
    unittest.main()
