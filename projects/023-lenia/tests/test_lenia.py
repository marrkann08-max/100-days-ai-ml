import unittest
from pathlib import Path

import numpy as np

from lenia.search import evaluate, mutate, random_genome, spread_radius
from lenia.world import Rule, World, growth, kernel

CREATURES = Path(__file__).resolve().parent.parent / "creatures"


class WorldTests(unittest.TestCase):
    def test_kernel_sums_to_one(self):
        for rings in ((1.0,), (0.5, 1.0, 0.7)):
            k = np.real(np.fft.ifft2(kernel(Rule(rings=rings), 64)))
            self.assertAlmostEqual(k.sum(), 1.0, places=9)
            self.assertGreaterEqual(k.min(), -1e-12)

    def test_growth_peaks_at_mu(self):
        self.assertAlmostEqual(growth(0.15, 0.15, 0.02), 1.0)
        self.assertAlmostEqual(growth(5.0, 0.15, 0.02), -1.0)

    def test_empty_world_stays_empty(self):
        w = World(size=48)
        w.step(20)
        self.assertEqual(w.mass(), 0.0)

    def test_values_stay_between_0_and_1(self):
        w = World(size=48)
        w.a = np.random.default_rng(0).random((48, 48))
        w.step(30)
        self.assertTrue((w.a >= 0).all() and (w.a <= 1).all())

    def test_centre_wraps(self):
        w = World(size=40)
        w.a[10, 0] = w.a[10, 39] = 1.0               # a blob straddling the edge
        c = w.centre()
        self.assertTrue(c[0] < 1 or c[0] > 38)
        self.assertAlmostEqual(c[1], 10, places=6)


class SearchTests(unittest.TestCase):
    def test_mutation_stays_in_range(self):
        rng = np.random.default_rng(0)
        g = random_genome(rng)
        for _ in range(50):
            g = mutate(g, rng, scale=3)
        self.assertTrue(0.05 <= g.rule.mu <= 0.45 and 0.005 <= g.rule.sigma <= 0.08)
        self.assertTrue((g.patch >= 0).all() and (g.patch <= 1).all())

    def test_compact_blob_has_small_spread(self):
        w = World(size=64)
        w.a[30:34, 30:34] = 1
        self.assertLess(spread_radius(w), 3)
        w.a[0:4, 0:4] = 1
        self.assertGreater(spread_radius(w), 9)

    @unittest.skipUnless(list(CREATURES.glob("*.npz")), "no saved creatures")
    def test_saved_creature_is_a_living_glider(self):
        d = np.load(sorted(CREATURES.glob("*.npz"))[0])
        from lenia.search import Genome
        rule = Rule(radius=int(d["radius"]), mu=float(d["mu"]), sigma=float(d["sigma"]), dt=float(d["dt"]),
                    rings=tuple(float(r) for r in d["rings"]))
        score, info = evaluate(Genome(rule, d["patch"]))
        self.assertEqual(info["fate"], "glider")



class LifetimeTests(unittest.TestCase):
    def test_saved_creatures_last_or_are_known_to_fade(self):
        from lenia.app import load_creatures
        from lenia.search import lifetime
        lives = {name: lifetime(rule, patch, max_steps=1500) for name, rule, patch in load_creatures()}
        # creature 5 was saved before the long-run check existed; it fades at about step 350
        self.assertIsNotNone(lives.pop("creature 5"))
        for name, life in lives.items():
            with self.subTest(name):
                self.assertIsNone(life)

    def test_empty_patch_dies_immediately(self):
        import numpy as np
        from lenia.search import lifetime
        from lenia.world import Rule
        self.assertEqual(lifetime(Rule(), np.zeros((20, 20)), max_steps=200), 50)

if __name__ == "__main__":
    unittest.main()
