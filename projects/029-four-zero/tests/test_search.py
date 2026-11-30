import unittest

import numpy as np
import torch

from fourzero.game import Board, from_moves
from fourzero.mcts import az_player, policy, search
from fourzero.net import PolicyValueNet


class UniformNet:
    """Stands in for an untrained network: equal priors, value 0."""

    def evaluate(self, board):
        p = np.zeros(7)
        p[board.legal()] = 1 / len(board.legal())
        return p, 0.0


class SearchTests(unittest.TestCase):
    def test_net_shapes_and_masked_prior(self):
        torch.manual_seed(0)
        net = PolicyValueNet()
        logits, v = net(torch.zeros(4, 2, 6, 7))
        self.assertEqual(logits.shape, (4, 7))
        self.assertEqual(v.shape, (4,))
        b = from_moves("000000")
        p, value = net.evaluate(b)
        self.assertEqual(p[0], 0)
        self.assertAlmostEqual(p.sum(), 1, places=6)
        self.assertTrue(-1 <= value <= 1)

    def test_search_finds_win_in_one_even_with_a_blind_network(self):
        counts = search(UniformNet(), from_moves("001122"), sims=60)
        self.assertEqual(int(np.argmax(counts)), 3)

    def test_search_blocks_with_a_blind_network(self):
        counts = search(UniformNet(), from_moves("0011226"), sims=200)
        self.assertEqual(int(np.argmax(counts)), 3)

    def test_counts_add_up_and_skip_illegal_columns(self):
        b = from_moves("000000")
        counts = search(UniformNet(), b, sims=40, noise=(1.0, 0.25), rng=np.random.default_rng(0))
        self.assertEqual(counts.sum(), 40)
        self.assertEqual(counts[0], 0)

    def test_policy_temperature(self):
        c = np.array([1, 3, 0, 0, 0, 0, 6.0])
        self.assertEqual(policy(c, 0).tolist(), [0, 0, 0, 0, 0, 0, 1])
        self.assertAlmostEqual(policy(c, 1)[1], 0.3)

    def test_player_returns_a_legal_move(self):
        torch.manual_seed(0)
        move = az_player(PolicyValueNet(), sims=10)(Board())
        self.assertIn(move, range(7))


if __name__ == "__main__":
    unittest.main()
