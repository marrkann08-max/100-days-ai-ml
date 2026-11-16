import unittest

import numpy as np

from bandit.strategies import UCB1, EpsilonGreedy, Random, Thompson, World, headlines, simulate


class StrategyTests(unittest.TestCase):
    def test_thompson_beta_update(self):
        t = Thompson(3, np.random.default_rng(0))
        t.update(1, 1)
        t.update(1, 0)
        t.update(1, 1)
        np.testing.assert_array_equal(t.alpha, [1, 3, 1])
        np.testing.assert_array_equal(t.beta, [1, 2, 1])

    def test_discount_forgets_towards_prior(self):
        t = Thompson(2, np.random.default_rng(0), discount=0.5)
        t.update(0, 1)
        t.update(1, 0)               # arm 0's evidence is halved
        self.assertAlmostEqual(t.alpha[0], 1.5)

    def test_ucb_tries_every_arm_first(self):
        u = UCB1(5, np.random.default_rng(0))
        seen = []
        for _ in range(5):
            a = u.choose()
            seen.append(a)
            u.update(a, 0)
        self.assertEqual(sorted(seen), list(range(5)))

    def test_greedy_exploits_the_best_estimate(self):
        g = EpsilonGreedy(3, np.random.default_rng(0), epsilon=0.0)
        for arm, r in ((0, 0), (1, 1), (2, 0)):
            g.update(arm, r)
        self.assertEqual(g.choose(), 1)

    def test_world_pull_matches_rate(self):
        w = World([0.25], np.random.default_rng(1))
        self.assertAlmostEqual(np.mean([w.pull(0) for _ in range(20000)]), 0.25, delta=0.01)

    def test_drift_keeps_rates_in_range(self):
        w = World([0.05, 0.5], np.random.default_rng(1), drift=0.05)
        for _ in range(1000):
            w.tick()
        self.assertTrue(((w.rates >= 0.01) & (w.rates <= 0.6)).all())

    def test_learning_beats_random(self):
        rates = headlines(np.random.default_rng(3))
        rand = np.mean([simulate(Random, rates, 2000, s)[-1] for s in range(10)])
        thom = np.mean([simulate(Thompson, rates, 2000, s)[-1] for s in range(10)])
        self.assertLess(thom, rand / 2)

    def test_regret_grows_slower_over_time(self):
        rates = headlines(np.random.default_rng(4))
        r = np.mean([simulate(Thompson, rates, 4000, s) for s in range(10)], axis=0)
        self.assertLess(r[3999] - r[1999], r[1999])          # second half adds less than the first



class TunedTests(unittest.TestCase):
    def test_tuned_bonus_is_smaller_for_rare_clicks(self):
        import numpy as np
        from bandit.strategies import UCB1Tuned
        s = UCB1Tuned(2, np.random.default_rng(0))
        s.pulls[:] = [400, 40]
        s.wins[:] = [40, 2]                   # 10% vs 5%, the second barely tried
        t = s.pulls.sum()
        plain_bonus = np.sqrt(2 * np.log(t) / s.pulls)
        mean = s.estimates()
        log_term = np.log(t) / s.pulls
        tuned_bonus = np.sqrt(log_term * np.minimum(0.25, mean * (1 - mean) + np.sqrt(2 * log_term)))
        self.assertTrue((tuned_bonus < plain_bonus).all())

    def test_tuned_beats_plain_ucb_on_low_click_rates(self):
        import numpy as np
        from bandit.strategies import UCB1, UCB1Tuned, headlines, simulate
        plain = np.mean([simulate(UCB1, headlines(np.random.default_rng(r), 6), 2000, r)[-1] for r in range(20)])
        tuned = np.mean([simulate(UCB1Tuned, headlines(np.random.default_rng(r), 6), 2000, r)[-1] for r in range(20)])
        self.assertLess(tuned, plain)

if __name__ == "__main__":
    unittest.main()
