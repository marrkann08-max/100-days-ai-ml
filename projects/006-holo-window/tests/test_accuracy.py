import unittest

import numpy as np

from accuracy import landmarks_for, H, W
from holo_window.config import Settings
from holo_window.geometry import eye_from_landmarks


class SimulatedCameraTests(unittest.TestCase):
    def test_noiseless_landmarks_give_back_the_true_eye(self):
        settings = Settings()
        rng = np.random.default_rng(0)
        for eye in ([0, 0, 60], [8, 2, 45], [-12, -5, 110]):
            got = eye_from_landmarks(landmarks_for(np.array(eye, float), settings, rng, 0.0), (W, H), settings)
            np.testing.assert_allclose(got, eye, atol=1e-9)

    def test_depth_error_grows_faster_than_distance(self):
        settings = Settings()

        def mean_depth_error(d):
            rng = np.random.default_rng(1)
            true = np.array([0, 0, d], float)
            return np.mean([abs(eye_from_landmarks(landmarks_for(true, settings, rng, 1.0), (W, H), settings)[2] - d)
                            for _ in range(400)])

        near, far = mean_depth_error(40), mean_depth_error(80)
        self.assertGreater(far / near, 3)       # roughly distance squared: twice as far, ~4x the error


if __name__ == "__main__":
    unittest.main()
