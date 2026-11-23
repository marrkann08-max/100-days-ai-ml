import unittest

import numpy as np

from gravity.physics import accelerations, energy, simulate
from gravity.search import MASS, initial_state, return_error

FIGURE_EIGHT_POS = np.array([[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0, 0]])
FIGURE_EIGHT_VEL = np.array([[0.466203685, 0.43236573], [0.466203685, 0.43236573], [-0.93240737, -0.86473146]])
FIGURE_EIGHT_T = 6.32591398


class PhysicsTests(unittest.TestCase):
    def test_newtons_third_law(self):
        pos = np.random.default_rng(0).normal(size=(4, 2))
        mass = np.array([1.0, 2.0, 0.5, 3.0])
        a = accelerations(pos, mass)
        np.testing.assert_allclose((a * mass[:, None]).sum(0), 0, atol=1e-10)

    def test_circular_orbit_period(self):
        # a light planet at radius 1 around mass 1: speed 1, period 2*pi
        p, _ = simulate([[0, 0], [1, 0]], [[0, 0], [0, 1]], [1.0, 1e-9], 0.001, int(2 * np.pi / 0.001))
        np.testing.assert_allclose(p[-1, 1], [1, 0], atol=2e-3)

    def test_energy_is_conserved(self):
        p, v = simulate(FIGURE_EIGHT_POS, FIGURE_EIGHT_VEL, MASS, 0.002, 6000)
        e0, e1 = energy(p[0], v[0], MASS), energy(p[-1], v[-1], MASS)
        self.assertLess(abs((e1 - e0) / e0), 1e-5)          # leapfrog error wobbles but does not grow

    def test_published_figure_eight_returns(self):
        p, v = simulate(FIGURE_EIGHT_POS, FIGURE_EIGHT_VEL, MASS, 0.001, int(round(FIGURE_EIGHT_T / 0.001)))
        self.assertLess(np.abs(p[-1] - p[0]).max(), 5e-3)


class SearchTests(unittest.TestCase):
    def test_initial_state_has_zero_momentum(self):
        _, vel = initial_state(0.9, 0.3, 0.5)
        np.testing.assert_allclose(vel.sum(0), 0, atol=1e-12)

    def test_figure_eight_in_search_coordinates(self):
        # the published orbit, rotated so the outer bodies start on the x axis and scaled to x = 1
        ang = np.arctan2(FIGURE_EIGHT_POS[1, 1], FIGURE_EIGHT_POS[1, 0])
        rot = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
        r = np.linalg.norm(FIGURE_EIGHT_POS[1])
        v = FIGURE_EIGHT_VEL[0] @ rot.T * np.sqrt(r)
        err, period = return_error([1.0, v[0], v[1], FIGURE_EIGHT_T * r ** -1.5])
        self.assertLess(err, 1e-2)

    def test_rejects_out_of_range(self):
        self.assertGreaterEqual(return_error([5.0, 0, 0, 3])[0], 1e2)


if __name__ == "__main__":
    unittest.main()
