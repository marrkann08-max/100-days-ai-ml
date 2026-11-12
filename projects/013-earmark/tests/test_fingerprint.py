import unittest

import numpy as np

from earmark.fingerprint import Database, add_noise, hashes, peaks, spectrogram
from earmark.songs import RATE, compose, library


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = library(n=6, seconds=20)
        cls.db = Database()
        for title, audio in cls.lib.items():
            cls.db.add(title, audio)

    def test_songs_are_repeatable_and_different(self):
        np.testing.assert_array_equal(compose(3, 5), compose(3, 5))
        self.assertFalse(np.allclose(compose(3, 5), compose(4, 5)))

    def test_pure_tone_peak_at_right_frequency(self):
        t = np.arange(RATE) / RATE
        spec = spectrogram(np.sin(2 * np.pi * 1000 * t))
        _, f = peaks(spec)
        self.assertTrue(np.all(np.abs(f * RATE / 1024 - 1000) < RATE / 1024 * 1.5))

    def test_clean_clip_found_at_right_place(self):
        for title, song in self.lib.items():
            start = 7 * RATE
            m = self.db.identify(song[start:start + 3 * RATE])
            self.assertEqual(m.title, title)
            self.assertAlmostEqual(m.offset_s, 7.0, delta=0.05)

    def test_survives_noise_and_volume_change(self):
        rng = np.random.default_rng(0)
        title, song = list(self.lib.items())[2]
        clip = 0.3 * add_noise(song[4 * RATE:7 * RATE], 5, rng)
        self.assertEqual(self.db.identify(clip).title, title)

    def test_hashes_are_shift_invariant(self):
        song = self.lib[next(iter(self.lib))]
        a = {h for h, _ in hashes(song[:4 * RATE])}
        b = {h for h, _ in hashes(song[1024:1024 + 4 * RATE])}   # shift by exactly 4 hops
        self.assertGreater(len(a & b) / len(a), 0.8)

    def test_silence_matches_nothing(self):
        self.assertIsNone(self.db.identify(np.zeros(3 * RATE, np.float32)))

    def test_noise_level(self):
        rng = np.random.default_rng(1)
        x = np.sin(np.linspace(0, 200, 50000)).astype(np.float32)
        noisy = add_noise(x, 10, rng)
        snr = 10 * np.log10(np.mean(x ** 2) / np.mean((noisy - x) ** 2))
        self.assertAlmostEqual(snr, 10, delta=0.2)


if __name__ == "__main__":
    unittest.main()
