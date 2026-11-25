import unittest

import numpy as np

from watch.detectors import PCA, SHAPE, Background, FrameDiff, Threshold, prepare
from watch.scene import video


class DetectorTests(unittest.TestCase):
    def test_prepare_shrinks_and_averages(self):
        img = np.zeros((240, 320, 3))
        img[:, 160:] = 1
        v = prepare(img).reshape(SHAPE)
        self.assertEqual(v.shape, SHAPE)
        self.assertAlmostEqual(v[:, :20].mean(), 0)
        self.assertAlmostEqual(v[:, 20:].mean(), 1)
        np.testing.assert_allclose(prepare((img * 255).astype(np.uint8)), prepare(img))

    def test_pca_explains_variation_it_has_seen(self):
        rng = np.random.default_rng(0)
        base, lamp = rng.random(1200), rng.random(1200)
        normal = np.array([base * rng.uniform(0.5, 1.5) + lamp * rng.integers(0, 2) for _ in range(100)])
        p = PCA(2).fit(normal)
        seen = base * 0.8 + lamp
        unseen = seen.copy()
        unseen[:100] += 1.0
        self.assertLess(p.score(seen), 1e-8)
        self.assertGreater(p.score(unseen), 0.1)

    def test_background_and_frame_diff(self):
        frames = np.zeros((5, 1200))
        self.assertEqual(Background().fit(frames).score(np.ones(1200)), 1.0)
        fd = FrameDiff().fit(frames)
        self.assertEqual(fd.score(np.zeros(1200)), 0.0)
        self.assertEqual(fd.score(np.ones(1200)), 1.0)

    def test_threshold_ignores_outliers_in_training(self):
        th = Threshold(k=5).fit([1.0] * 99 + [100.0])
        self.assertLess(th.level, 2)

    def test_pca_catches_the_standing_visitor(self):
        raw = list(video(700, seed=3, visits=((450, 500, 650),)))
        x = np.array([prepare(f) for f, _ in raw])
        y = np.array([h for _, h in raw])
        p = PCA(8).fit(x[:400])
        th = Threshold().fit([p.score(v) for v in x[:400]])
        alarms = np.array([th(p.score(v)) for v in x[400:]])
        self.assertGreater(alarms[y[400:]].mean(), 0.9)
        self.assertLess(alarms[~y[400:]].mean(), 0.05)


if __name__ == "__main__":
    unittest.main()
