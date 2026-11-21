import unittest

import numpy as np

from hiddenink.detect import Logistic, auc, chi_square_p
from hiddenink.images import photo, random_message
from hiddenink.stego import capacity, hide, reveal


class StegoTests(unittest.TestCase):
    def setUp(self):
        self.img = photo(0)

    def test_round_trip_both_methods(self):
        for method in ("replace", "match"):
            out = hide(self.img, "hello, élan ✓", "pw", method)
            self.assertEqual(reveal(out, "pw"), "hello, élan ✓")

    def test_changes_are_invisible(self):
        out = hide(self.img, "x" * 2000, "pw", "match")
        self.assertLessEqual(np.abs(out.astype(int) - self.img).max(), 1)

    def test_wrong_password_does_not_reveal(self):
        out = hide(self.img, "secret plans", "right")
        try:
            got = reveal(out, "wrong")
        except ValueError:
            got = None
        self.assertNotEqual(got, "secret plans")

    def test_wrong_password_is_reported_not_garbage(self):
        out = hide(self.img, "secret plans", "right")
        for guess in ("wrong", "", "Right", "right "):
            with self.subTest(guess), self.assertRaises(ValueError):
                reveal(out, guess)

    def test_bits_in_the_image_are_not_the_plain_message(self):
        from hiddenink.stego import _bits, _order
        message = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        out = hide(self.img, message, "pw", "replace")
        flat = out.reshape(-1)
        stored = np.packbits(flat[_order(flat.size, "pw")[32:32 + 8 * len(message)]] & 1).tobytes()
        self.assertNotEqual(stored, message.encode())
        self.assertGreater(len(set(stored)), 10)      # encrypted bytes look random, not 32 copies of "A"

    def test_clean_image_has_no_message(self):
        with self.assertRaises(ValueError):
            reveal(self.img, "pw")

    def test_capacity_limit(self):
        with self.assertRaises(ValueError):
            hide(self.img, b"a" * (capacity(self.img) + 1))
        out = hide(self.img, b"a" * capacity(self.img))
        self.assertEqual(len(reveal(out)), capacity(self.img))

    def test_match_handles_extreme_values(self):
        img = np.zeros((16, 16, 3), np.uint8)
        img[:8] = 255
        out = hide(img, random_message(np.random.default_rng(0), 80), method="match")
        self.assertTrue(out.dtype == np.uint8)
        self.assertEqual(len(reveal(out)), 80)


class DetectTests(unittest.TestCase):
    def test_chi_square_flags_full_replacement(self):
        rng = np.random.default_rng(1)
        clean = [photo(i) for i in range(10, 30)]
        stego = [hide(im, random_message(rng, capacity(im)), "k") for im in clean]
        self.assertGreater(auc([chi_square_p(i) for i in clean], [chi_square_p(i) for i in stego]), 0.85)

    def test_auc_extremes(self):
        self.assertEqual(auc([0, 0.1], [0.9, 1]), 1.0)
        self.assertEqual(auc([0.5], [0.5]), 0.5)

    def test_logistic_separates_simple_data(self):
        rng = np.random.default_rng(2)
        x = np.vstack([rng.normal(-1, 1, (200, 3)), rng.normal(1, 1, (200, 3))])
        y = np.array([0] * 200 + [1] * 200)
        acc = ((Logistic().fit(x, y).prob(x) > 0.5) == y).mean()
        self.assertGreater(acc, 0.9)


if __name__ == "__main__":
    unittest.main()
