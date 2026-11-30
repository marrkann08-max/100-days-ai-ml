import unittest

import numpy as np

from wordatlas.corpus import Vocab, window_pairs

TEXT = ("the cat sat on the mat the dog sat on the log the cat saw the dog " * 20).split()


class CorpusTests(unittest.TestCase):
    def test_vocab_is_sorted_by_frequency_and_drops_rare_words(self):
        v = Vocab(TEXT + ["unicorn"], min_count=2)
        self.assertEqual(v.words[0], "the")
        self.assertNotIn("unicorn", v.index)
        self.assertTrue((np.diff(v.counts) <= 0).all())
        self.assertEqual(len(v.encode(["cat", "unicorn", "dog"])), 2)

    def test_subsampling_keeps_rare_words_and_drops_frequent_ones(self):
        v = Vocab(TEXT, min_count=1)
        p = v.keep_probability(t=1e-2)
        self.assertLess(p[v.index["the"]], p[v.index["mat"]])
        self.assertTrue(((p > 0) & (p <= 1)).all())
        ids = v.encode(TEXT)
        kept = v.subsample(ids, np.random.default_rng(0), t=1e-2)
        self.assertLess((kept == v.index["the"]).mean(), (ids == v.index["the"]).mean())

    def test_window_pairs_are_real_neighbours_within_the_window(self):
        ids = np.arange(50, dtype=np.int32)          # word i is simply i, so distance = |a - b|
        c, x = window_pairs(ids, 3, np.random.default_rng(0))
        d = np.abs(c - x)
        self.assertTrue(((d >= 1) & (d <= 3)).all())
        self.assertEqual(len(c), len(x))
        # dynamic window: distance-1 pairs are the most common
        self.assertGreater((d == 1).sum(), (d == 3).sum())

    def test_pairs_are_symmetric_in_expectation(self):
        ids = np.arange(200, dtype=np.int32)
        c, x = window_pairs(ids, 5, np.random.default_rng(1))
        right, left = (x > c).sum(), (x < c).sum()
        self.assertLess(abs(right - left) / (right + left), 0.1)


if __name__ == "__main__":
    unittest.main()
