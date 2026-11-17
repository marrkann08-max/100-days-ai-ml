import math
import unittest

from ghostwriter.corpus import _split
from ghostwriter.model import CharModel

TEXT = "the cat sat on the mat. the cat ate the rat. the rat sat on the cat. " * 20


class ModelTests(unittest.TestCase):
    def test_distribution_sums_to_one(self):
        m = CharModel(4).fit(TEXT)
        for ctx in ("the c", "zzz", "", "at."):
            self.assertAlmostEqual(sum(m.distribution(ctx).values()), 1.0, places=9)

    def test_learns_obvious_continuations(self):
        m = CharModel(4).fit(TEXT)
        d = m.distribution("the ")
        top = max(d, key=d.get)
        self.assertIn(top, "cmr")
        self.assertGreater(m.distribution("ca")["t"], 0.9)

    def test_unseen_characters_still_possible(self):
        m = CharModel(3).fit(TEXT)
        self.assertGreater(m.distribution("xyz")["q" if "q" in m.vocab else "e"], 0)

    def test_higher_order_predicts_repetitive_text_better(self):
        held = "the cat sat on the rat. "
        self.assertLess(CharModel(5).fit(TEXT).bits_per_char(held), CharModel(1).fit(TEXT).bits_per_char(held))

    def test_unigram_matches_uniformish_bound(self):
        m = CharModel(1).fit(TEXT)
        self.assertLess(m.bits_per_char(TEXT[:200]), math.log2(len(m.vocab)) + 0.01)

    def test_greedy_generation_is_deterministic(self):
        m = CharModel(4).fit(TEXT)
        self.assertEqual(m.generate("the", 30, temperature=0), m.generate("the", 30, temperature=0))
        self.assertTrue(m.generate("the", 30, 0).startswith("the"))

    def test_split_holds_out_every_tenth_document(self):
        docs = [f"doc{i}" for i in range(20)]
        train, held = _split(docs)
        self.assertEqual(held, "doc9\ndoc19")
        self.assertNotIn("doc9", train.split("\n"))



class SurpriseTests(unittest.TestCase):
    def test_typo_line_is_the_most_surprising(self):
        from ghostwriter.model import CharModel
        normal = "def add(a, b):\n    return a + b\n\n"
        model = CharModel(5).fit(normal * 40 + "for item in items:\n    print(item)\n" * 40)
        text = "def add(a, b):\n    return a + b\n\ndef add(a, b):\n    retrun a + b\n"
        ranked = model.line_surprise(text)
        self.assertEqual(ranked[0][0], 5)            # line 5 has the typo
        self.assertEqual(len(ranked), 4)             # blank line skipped

if __name__ == "__main__":
    unittest.main()
