import unittest

import numpy as np

from qmaze.agent import GOAL_REWARD, LAVA_REWARD, STEP_REWARD, WALL_REWARD, Agent
from qmaze.maze import FLOOR, LAVA, WALL, generate, shortest_path


class MazeTests(unittest.TestCase):
    def test_maze_is_solvable_and_bordered(self):
        for seed in range(5):
            grid, start, goal = generate(seed=seed)
            self.assertIsNotNone(shortest_path(grid, start, goal))
            self.assertTrue((grid[0] == WALL).all() and (grid[-1] == WALL).all())
            self.assertTrue((grid[:, 0] == WALL).all() and (grid[:, -1] == WALL).all())

    def test_lava_placed_off_the_best_path(self):
        grid, start, goal = generate(seed=3, lava=6)
        self.assertEqual((grid == LAVA).sum(), 6)
        self.assertTrue(all(grid[c] == FLOOR for c in shortest_path(grid, start, goal)))

    def test_same_seed_same_maze(self):
        np.testing.assert_array_equal(generate(seed=7)[0], generate(seed=7)[0])


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.grid, self.start, self.goal = generate(9, 11, lava=2, seed=1)

    def test_bellman_update(self):
        a = Agent(self.grid, self.start, self.goal, alpha=0.5, gamma=0.9)
        s, s2 = (1, 1), (1, 2)
        a.q[s2] = [0, 10, 0, 0]
        a.learn(s, 1, -1.0, s2, False)
        self.assertAlmostEqual(a.q[s][1], 0.5 * (-1 + 0.9 * 10))
        a.learn(s, 2, 100.0, s2, True)            # terminal: no future value
        self.assertAlmostEqual(a.q[s][2], 50.0)

    def test_walls_block_and_cost(self):
        a = Agent(self.grid, self.start, self.goal)
        s, r, done = a.move(self.start, 0)        # up from (1,1) is the border wall
        self.assertEqual((s, r, done), (self.start, WALL_REWARD, False))

    def test_learns_the_shortest_path(self):
        a = Agent(self.grid, self.start, self.goal, seed=0)
        a.run_episodes(400)
        path = a.greedy_path()
        self.assertEqual(path[-1], self.goal)
        self.assertEqual(len(path), len(shortest_path(self.grid, self.start, self.goal)))

    def test_learns_to_avoid_lava(self):
        a = Agent(self.grid, self.start, self.goal, seed=0)
        a.run_episodes(400)
        for cell in zip(*np.nonzero(self.grid == LAVA)):
            self.assertNotIn(tuple(cell), a.greedy_path())

    def test_episodes_get_shorter(self):
        a = Agent(self.grid, self.start, self.goal, seed=2)
        a.run_episodes(300)
        self.assertLess(np.mean(a.history[-20:]), np.mean(a.history[:20]) / 3)

    def test_reward_constants_make_sense(self):
        self.assertLess(LAVA_REWARD, WALL_REWARD)
        self.assertLess(WALL_REWARD, STEP_REWARD)
        self.assertGreater(GOAL_REWARD, 0)



class SarsaTests(unittest.TestCase):
    def test_sarsa_target_uses_the_action_taken_not_the_best(self):
        grid, start, goal = generate(rows=7, cols=7, lava=0, seed=0)
        q, sarsa = Agent(grid, start, goal, method="q"), Agent(grid, start, goal, method="sarsa")
        for a in (q, sarsa):
            a.q[:] = 0
            a.q[(1, 2)] = [0, 10, 0, -10]          # next state: best action worth 10, another worth -10
            a.learn((1, 1), 1, -1, (1, 2), False, a2=3)
        self.assertAlmostEqual(q.q[(1, 1)][1], 0.5 * (-1 + 0.95 * 10))
        self.assertAlmostEqual(sarsa.q[(1, 1)][1], 0.5 * (-1 + 0.95 * -10))

    def test_sarsa_solves_a_maze(self):
        grid, start, goal = generate(rows=9, cols=11, lava=3, seed=2)
        a = Agent(grid, start, goal, alpha=0.2, seed=0, method="sarsa")
        a.run_episodes(400)
        self.assertEqual(a.greedy_path()[-1], goal)

    def test_unknown_method_is_rejected(self):
        grid, start, goal = generate(rows=7, cols=7, lava=0, seed=0)
        with self.assertRaises(ValueError):
            Agent(grid, start, goal, method="dqn")

if __name__ == "__main__":
    unittest.main()
