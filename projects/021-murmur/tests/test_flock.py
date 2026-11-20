import unittest

import numpy as np

from murmur.flock import CLASSIC, HIGH, LOW, WORLD, World, evolve, survival


class FlockTests(unittest.TestCase):
    def test_wrap_takes_the_short_way_round(self):
        self.assertAlmostEqual(World.wrap(np.array([WORLD - 10.0]))[0], -10.0)
        self.assertAlmostEqual(World.wrap(np.array([10.0]))[0], 10.0)

    def test_birds_keep_constant_speed_and_stay_in_world(self):
        w = World(CLASSIC, birds=40, seed=1)
        for _ in range(50):
            w.step()
        speeds = np.linalg.norm(w.vel[w.alive], axis=1)
        np.testing.assert_allclose(speeds, w.bird_speed, rtol=1e-6)
        self.assertTrue(((w.pos >= 0) & (w.pos < WORLD)).all())

    def test_alignment_makes_headings_agree(self):
        g = np.array([0.0, 3.0, 0.0, 0.0, 0.0, 400.0])          # alignment only, everyone visible
        w = World(g, birds=30, seed=2)
        w.hawk = np.array([-1e6, -1e6])                          # hawk far away
        spread = lambda: np.linalg.norm(w.vel.mean(0)) / w.bird_speed
        before = spread()
        for _ in range(60):
            w.step(hawk_target=(-1e6, -1e6))
        self.assertGreater(spread(), max(before, 0.9))

    def test_hawk_catches_a_bird_that_sits_still(self):
        w = World(np.zeros(6) + [0, 0, 0, 0, 0, 30], birds=1, seed=0, bird_speed=1e-6)
        w.pos[0] = [450, 450]
        for _ in range(400):
            w.step()
            if not w.alive[0]:
                break
        self.assertFalse(w.alive[0])
        self.assertEqual(w.caught, 1)

    def test_fleeing_helps(self):
        no_flee = survival(CLASSIC, seeds=(0, 1), steps=400, birds=40)
        flee = survival(CLASSIC + [0, 0, 0, 5, 0, 20], seeds=(0, 1), steps=400, birds=40)
        self.assertGreater(flee, no_flee)

    def test_evolution_returns_valid_genome(self):
        best, history = evolve(generations=2, population=4, seed=0)
        self.assertTrue(((best >= LOW) & (best <= HIGH)).all())
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
