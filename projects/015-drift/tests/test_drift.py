import unittest

import numpy as np

from drift.evolve import N_IN, N_WEIGHTS, RAY_LEN, Evolution, Race, load_champion, save_champion, sense, think
from drift.track import Track, random_track


def corridor():
    """A long straight road 60 px wide, as a thin rectangle loop."""
    return Track(np.array([[100, 320], [800, 320], [800, 321], [100, 321]], float), width=60)


class DriftTests(unittest.TestCase):
    def test_rays_measure_distance_to_edge(self):
        t = corridor()
        pos = np.array([[400.0, 320.5]])
        d = sense(t, pos, np.array([0.0]))[0]
        self.assertEqual(d[3], 1.0)                     # straight ahead: clear for the full ray
        side = sense(t, pos, np.array([np.pi / 2]))[0][3] * RAY_LEN
        self.assertAlmostEqual(side, 32, delta=5)       # half the width to the side

    def test_network_output_shape_and_range(self):
        rng = np.random.default_rng(0)
        out = think(rng.standard_normal((5, N_WEIGHTS)), rng.standard_normal((5, N_IN)))
        self.assertEqual(out.shape, (5, 2))
        self.assertTrue((np.abs(out) <= 1).all())

    def test_track_start_is_on_road(self):
        for s in range(5):
            t = Track(random_track(s))
            self.assertTrue(t.on_road(t.start[None])[0])

    def test_progress_wraps_round_the_loop(self):
        t = Track(random_track(0))
        race = Race(t, np.zeros((1, N_WEIGHTS)))
        n = len(t.centre)
        race.idx[:] = n - 2
        race.pos[:] = t.centre[n - 2]
        race.heading[:] = np.arctan2(*(t.centre[1] - t.centre[n - 2])[::-1])
        race.speed[:] = 7
        before = race.progress.copy()
        race.step()
        self.assertGreater(race.progress[0], before[0])
        self.assertLess(race.progress[0] - before[0], 10)

    def test_evolution_improves(self):
        evo = Evolution(population=60, seed=0)
        evo.train([Track(random_track(0))], 6)
        self.assertGreater(max(evo.best_history), 1.0)          # at least one full lap
        self.assertGreaterEqual(evo.best_history[-1], evo.best_history[0] - 1e-9)

    def test_elites_survive_unchanged(self):
        evo = Evolution(population=12, elite=3, seed=2)
        fit = np.arange(12, dtype=float)
        top = evo.genomes[[11, 10, 9]].copy()
        evo.next_generation(fit)
        np.testing.assert_array_equal(evo.genomes[:3], top)



class ChampionFileTests(unittest.TestCase):
    def test_round_trip_drives_the_same(self):
        import tempfile
        from pathlib import Path
        evo = Evolution(seed=3)
        track = Track(random_track(4))
        evo.train([track], 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.npz"
            save_champion(path, evo.champion, evo.generation)
            genome, gen = load_champion(path)
        self.assertEqual(gen, 2)
        np.testing.assert_array_equal(genome, evo.champion)
        self.assertEqual(Race(track, genome[None]).run()[0], Race(track, evo.champion[None]).run()[0])

    def test_wrong_size_is_refused(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npz"
            save_champion(path, np.zeros(N_WEIGHTS - 1))
            with self.assertRaises(ValueError):
                load_champion(path)

if __name__ == "__main__":
    unittest.main()
