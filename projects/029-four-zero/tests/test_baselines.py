import unittest

from fourzero.baselines import greedy_player, play_game, random_player, rollout_player, safe_moves
from fourzero.game import from_moves


class BaselineTests(unittest.TestCase):
    def test_greedy_takes_a_win(self):
        b = from_moves("001122")                      # X to move, 3 wins
        self.assertEqual(greedy_player(0)(b), 3)

    def test_greedy_blocks_a_threat(self):
        b = from_moves("0011226")                     # O to move, must block 3
        self.assertEqual(greedy_player(0)(b), 3)

    def test_safe_moves_avoid_giving_away_a_win(self):
        # O holds (1,0), (1,1), (1,2); if X drops into the empty column 3, O completes the row on top
        b = from_moves("00116262")
        self.assertEqual(b.winning_moves(-b.player), [])
        self.assertNotIn(3, safe_moves(b))
        self.assertNotEqual(greedy_player(0)(b), 3)

    def test_rollout_search_finds_a_win_in_one(self):
        self.assertEqual(rollout_player(200, seed=0)(from_moves("001122")), 3)

    def test_rollout_search_blocks(self):
        self.assertEqual(rollout_player(400, seed=0)(from_moves("0011226")), 3)

    def test_games_end_with_a_result(self):
        for i in range(10):
            self.assertIn(play_game(random_player(i), random_player(i + 100)), (1, -1, 0))

    def test_strength_order(self):
        wins = sum(play_game(greedy_player(i), random_player(i)) == 1 for i in range(30))
        self.assertGreaterEqual(wins, 27)


if __name__ == "__main__":
    unittest.main()
