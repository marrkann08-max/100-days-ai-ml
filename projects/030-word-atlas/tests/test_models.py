import unittest

import numpy as np
import torch

from wordatlas.corpus import Vocab
from wordatlas.ppmi import cooccurrence, ppmi_vectors
from wordatlas.sgns import SkipGram, noise_table, train
from wordatlas.vectors import Vectors, analogy_accuracy, summarise


def toy_corpus(n=40000, seed=0):
    """Two 'topics' that never mix inside a sentence: animals and vehicles."""
    rng = np.random.default_rng(seed)
    topics = [["cat", "dog", "horse", "cow"], ["car", "bus", "train", "truck"]]
    words = []
    for _ in range(n // 8):
        words += list(rng.choice(topics[rng.integers(2)], 8))
    return words


class VectorTests(unittest.TestCase):
    def setUp(self):
        # a tiny hand-made space where "royal" and "female" are separate directions
        words = ["man", "woman", "king", "queen", "apple"]
        m = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 0, 0.1]], dtype=np.float32)
        self.v = Vectors(words, m)

    def test_analogy_solves_the_classic_example(self):
        self.assertEqual(self.v.analogy("man", "king", "woman", 1)[0][0], "queen")

    def test_nearest_excludes_the_word_itself(self):
        self.assertNotIn("king", [w for w, _ in self.v.nearest("king", 3)])

    def test_benchmark_counts_and_skips_unknown_words(self):
        sections = {"family": [("man", "king", "woman", "queen"), ("man", "king", "woman", "zebra")],
                    "gram8-plural": [("man", "woman", "king", "queen")]}
        acc = analogy_accuracy(self.v, sections)
        self.assertEqual(acc["family"], {"correct": 1, "asked": 1, "total": 2})
        s = summarise(acc)
        self.assertEqual(s["semantic"], 1.0)
        self.assertAlmostEqual(s["coverage"], 2 / 3)

    def test_save_and_load_round_trip(self):
        import tempfile
        from pathlib import Path
        path = Path(tempfile.mkdtemp()) / "v.npz"
        self.v.save(path)
        w = Vectors.load(path)
        self.assertEqual(w.words, self.v.words)
        self.assertAlmostEqual(w.similarity("king", "queen"), self.v.similarity("king", "queen"), places=2)


class ModelTests(unittest.TestCase):
    def test_noise_table_follows_count_to_the_three_quarters(self):
        t = noise_table(np.array([1000, 10]), size=200000).numpy()
        share = (t == 1).mean()
        expected = 10 ** 0.75 / (1000 ** 0.75 + 10 ** 0.75)
        self.assertAlmostEqual(share, expected, delta=0.005)

    def test_loss_is_log2_times_k_plus_one_at_start(self):
        torch.manual_seed(0)
        m = SkipGram(10, 8)                                   # output vectors start at zero
        loss = m(torch.tensor([1, 2]), torch.tensor([3, 4]), torch.tensor([[5, 6], [7, 8]]))
        self.assertAlmostEqual(loss.item(), 3 * np.log(2), places=5)

    def test_sgns_separates_two_topics(self):
        words = toy_corpus()
        vocab = Vocab(words, min_count=1)
        m = train(vocab, vocab.encode(words), dim=16, window=3, epochs=2, batch=512, subsample=1, log=None)
        v = Vectors(vocab.words, m)
        self.assertGreater(v.similarity("cat", "dog"), v.similarity("cat", "car"))
        self.assertGreater(v.similarity("bus", "truck"), v.similarity("bus", "horse"))

    def test_cooccurrence_counts_with_window_weights(self):
        ids = np.array([0, 1, 2], dtype=np.int32)
        rows, cols, vals = cooccurrence(ids, 3, window=2)
        got = {(int(r), int(c)): v for r, c, v in zip(rows, cols, vals)}
        self.assertEqual(got[(0, 1)], 1.0)                   # distance 1: full weight
        self.assertEqual(got[(0, 2)], 0.5)                   # distance 2 in a 2-word window: half
        self.assertEqual(got[(2, 0)], 0.5)                   # counted in both directions
        self.assertNotIn((0, 0), got)

    def test_ppmi_separates_two_topics(self):
        words = toy_corpus()
        vocab = Vocab(words, min_count=1)
        m, _ = ppmi_vectors(vocab.encode(words), vocab_size=len(vocab), window=3, dim=4)
        v = Vectors(vocab.words, m)
        self.assertGreater(v.similarity("cat", "dog"), v.similarity("cat", "car"))


if __name__ == "__main__":
    unittest.main()
