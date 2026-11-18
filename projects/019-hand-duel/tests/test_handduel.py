import tempfile
import unittest
from pathlib import Path

import numpy as np

from handduel.features import features, normalise
from handduel.learn import BEATS, MOVES, GestureReader, Opponent, result
from handduel.synthetic import POSES, hand, sample


class FeatureTests(unittest.TestCase):
    def test_ignores_position_size_and_tilt(self):
        p = hand(POSES["scissors"], np.random.default_rng(0), jitter=0)
        a = 0.7
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        moved = p @ rot.T * 0.2 + [0.6, 0.3]
        np.testing.assert_allclose(features(moved), features(p), atol=1e-9)

    def test_left_hand_matches_right_hand(self):
        p = hand(POSES["call me"], np.random.default_rng(1), jitter=0)
        mirrored = p * [-1, 1]
        np.testing.assert_allclose(features(mirrored, left_hand=True), features(p), atol=1e-9)

    def test_palm_points_up_with_unit_length(self):
        n = normalise(hand(POSES["paper"], np.random.default_rng(2)))
        np.testing.assert_allclose(n[0], [0, 0], atol=1e-12)
        np.testing.assert_allclose(n[9], [0, -1], atol=1e-9)


class ReaderTests(unittest.TestCase):
    def test_reads_simulated_gestures(self):
        rng = np.random.default_rng(3)
        r = GestureReader()
        for pose in POSES:
            for _ in range(30):
                p, left = sample(pose, rng)
                r.add(p, pose, left)
        ok = 0
        for pose in POSES:
            for _ in range(30):
                p, left = sample(pose, rng)
                ok += r.predict(p, left)[0] == pose
        self.assertGreater(ok / (30 * len(POSES)), 0.9)

    def test_save_and_load(self):
        r = GestureReader()
        p, left = sample("rock", np.random.default_rng(4))
        r.add(p, "rock", left)
        with tempfile.TemporaryDirectory() as d:
            r.save(Path(d) / "g.json")
            r2 = GestureReader().load(Path(d) / "g.json")
        self.assertEqual(r2.predict(p, left)[0], "rock")

    def test_empty_reader(self):
        self.assertEqual(GestureReader().predict(np.zeros((21, 2))), (None, 0.0))


class OpponentTests(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(result("rock", "scissors"), "win")
        self.assertEqual(result("rock", "paper"), "lose")
        self.assertEqual(result("paper", "paper"), "draw")
        for m in MOVES:
            self.assertEqual(result(BEATS[m], m), "win")

    def test_exploits_a_predictable_player(self):
        ai = Opponent(seed=0)
        ai_wins = 0
        for i in range(150):
            mine = ai.choose()
            human = MOVES[i % 3]                 # rock, paper, scissors, rock, ...
            ai.observe(human, mine)
            ai_wins += result(human, mine) == "lose" and i >= 50
        self.assertGreater(ai_wins / 100, 0.8)

    def test_cannot_beat_a_random_player_by_much(self):
        rng = np.random.default_rng(1)
        ai = Opponent(seed=1)
        wins = 0
        for _ in range(600):
            mine = ai.choose()
            human = MOVES[int(rng.integers(3))]
            ai.observe(human, mine)
            wins += result(human, mine) == "lose"
        self.assertLess(abs(wins / 600 - 1 / 3), 0.07)


if __name__ == "__main__":
    unittest.main()
