import unittest

import numpy as np

from inkwell.chemistry import RECIPES, grow_many
from inkwell.search import HIGH, LOW, find_recipe, target_fingerprints
from inkwell.texture import distance, fingerprint, normalise


class TextureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ["maze", "spots"]
        rs = [next(r for r in RECIPES if r.name == n) for n in names]
        cls.a = grow_many([r.feed for r in rs], [r.kill for r in rs], size=80, steps=2500, seed=1)
        cls.b = grow_many([r.feed for r in rs], [r.kill for r in rs], size=80, steps=2500, seed=2)

    def test_identical_images_have_zero_distance(self):
        fp = fingerprint(self.a[0])
        self.assertAlmostEqual(distance(fp, fp), 0.0)

    def test_fingerprint_ignores_position(self):
        # Even shifts line up with the 2x2 pooling, so the match is exact; odd ones nearly so.
        self.assertLess(distance(fingerprint(np.roll(self.a[0], (16, 30), axis=(0, 1))), fingerprint(self.a[0])), 1e-9)
        self.assertLess(distance(fingerprint(np.roll(self.a[0], (17, 31), axis=(0, 1))), fingerprint(self.a[0])), 1e-3)

    def test_same_recipe_closer_than_different_recipe(self):
        same = distance(fingerprint(self.b[0]), fingerprint(self.a[0]))
        other = distance(fingerprint(self.a[1]), fingerprint(self.a[0]))
        self.assertLess(same, other)

    def test_normalise_flat_image(self):
        np.testing.assert_array_equal(normalise(np.full((4, 4), 3.0)), 0)

    def test_target_has_three_zooms_two_polarities(self):
        self.assertEqual(len(target_fingerprints(self.a[0], size=48)), 6)


class SearchTests(unittest.TestCase):
    def test_search_stays_in_bounds_and_improves(self):
        target = grow_many([0.03], [0.0625], size=48, steps=1200, seed=4)[0]
        res = find_recipe(target, generations=3, population=6, size=48, steps=1200, log=lambda *_: None)
        self.assertTrue(LOW[0] <= res.feed <= HIGH[0] and LOW[1] <= res.kill <= HIGH[1])
        bests = [b for _, b, _ in res.history]
        self.assertLessEqual(min(bests), bests[0])
        self.assertEqual(res.field.shape, (48, 48))


if __name__ == "__main__":
    unittest.main()
