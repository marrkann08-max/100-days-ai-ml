import unittest

import numpy as np

from sketch.doodles import CLASSES, GRID, dataset, hand_drawn, rasterise
from sketch.model import guess, jitter, partial, teach, train


class DoodleTests(unittest.TestCase):
    def test_rasterise_centres_and_scales(self):
        small = [np.array([[0, 0], [1, 1]], float)]
        big = [np.array([[100, 100], [600, 600]], float)]
        np.testing.assert_allclose(rasterise(small), rasterise(big), atol=0.02)
        img = rasterise(big)
        self.assertEqual(img.shape, (GRID, GRID))
        self.assertTrue(0 <= img.min() and img.max() <= 1)

    def test_every_class_draws(self):
        rng = np.random.default_rng(0)
        for c in CLASSES:
            self.assertGreater(rasterise(hand_drawn(c, rng)).sum(), 10, c)

    def test_partial_keeps_drawing_order(self):
        s = [np.arange(20).reshape(10, 2).astype(float), np.arange(20, 40).reshape(10, 2).astype(float)]
        half = partial(s, 0.5)
        self.assertEqual(len(half), 1)
        np.testing.assert_array_equal(half[0], s[0])
        self.assertEqual(sum(len(p) for p in partial(s, 1.0)), 20)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train(per_class=150)

    def test_accuracy_on_fresh_doodles(self):
        x, y = dataset(per_class=30, seed=77)
        self.assertGreater(self.model.score(x, y), 0.9)

    def test_guess_returns_sorted_probabilities(self):
        g = guess(self.model, hand_drawn("star", np.random.default_rng(3)))
        probs = [p for _, p in g]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(g[0][0], "star")
        self.assertEqual(guess(self.model, []), [])

    def test_teaching_changes_its_mind(self):
        rng = np.random.default_rng(5)
        drawing = hand_drawn("circle", rng)
        before = dict(guess(self.model, drawing, top=len(CLASSES)))["moon"]
        teach(self.model, drawing, "moon", seed=0)
        after = dict(guess(self.model, drawing, top=len(CLASSES)))["moon"]
        self.assertGreater(after, before)

    def test_jitter_keeps_shape(self):
        rng = np.random.default_rng(2)
        d = hand_drawn("house", rng)
        self.assertEqual([len(s) for s in jitter(d, rng)], [len(s) for s in d])



class ForgettingTests(unittest.TestCase):
    def test_teaching_does_not_wipe_out_other_classes(self):
        import copy
        from sketch.doodles import CLASSES, hand_drawn, rasterise
        from sketch.model import load_or_train, teach
        model = copy.deepcopy(load_or_train(log=lambda *_: None))
        rng = np.random.default_rng(11)
        fresh = [(i, hand_drawn(c, rng)) for i, c in enumerate(CLASSES) for _ in range(10)]
        x = np.array([rasterise(s).ravel() for _, s in fresh])
        y = np.array([i for i, _ in fresh])
        drawing = [np.array([[0, 0], [1, 1]]) * 0.9, np.array([[0, 1], [1, 0]]) * 0.9]     # an X, not a known shape
        for k in range(3):
            teach(model, drawing, "star", seed=k)
        self.assertGreater((model.predict(x) == y).mean(), 0.85)

if __name__ == "__main__":
    unittest.main()
