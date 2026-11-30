import unittest

import numpy as np
import torch

import train
from fourzero.baselines import random_player
from fourzero.net import PolicyValueNet


class TrainTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        self.net = PolicyValueNet()

    def test_self_play_examples_are_consistent(self):
        examples, winner = train.self_play_game(self.net, sims=8, rng=np.random.default_rng(0))
        self.assertIn(winner, (1, -1, 0))
        self.assertEqual(len(examples) % 2, 0)                        # every position plus its mirror image
        for planes, pi, z in examples:
            self.assertEqual(planes.shape, (2, 6, 7))
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)
            self.assertIn(z, (1.0, -1.0, 0.0))
        if winner != 0:
            # the last position was the winner's turn, so its value target is +1
            self.assertEqual(examples[-2][2], 1.0)
            self.assertEqual(examples[-4][2], -1.0)

    def test_mirror_examples_flip_board_and_policy(self):
        examples, _ = train.self_play_game(self.net, sims=8, rng=np.random.default_rng(1))
        (p1, pi1, z1), (p2, pi2, z2) = examples[2], examples[3]
        self.assertTrue(np.array_equal(p1[:, :, ::-1], p2))
        self.assertTrue(np.array_equal(pi1[::-1], pi2))
        self.assertEqual(z1, z2)

    def test_training_on_a_fixed_batch_lowers_the_loss(self):
        rng = np.random.default_rng(2)
        data = []
        for _ in range(3):
            data += train.self_play_game(self.net, sims=8, rng=rng)[0]
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        first = sum(train.train_step(self.net, opt, data))
        for _ in range(60):
            last = sum(train.train_step(self.net, opt, data))
        self.assertLess(last, first)

    def test_score_counts_wins_draws_and_alternates_sides(self):
        always_three = lambda b: 3 if 3 in b.legal() else b.legal()[0]
        s = train.score(always_three, random_player(0), 10)
        self.assertTrue(0 <= s <= 1)
        self.assertEqual(train.score(always_three, always_three, 2), 0.5)   # first player wins each time: 1 + 0


if __name__ == "__main__":
    unittest.main()
