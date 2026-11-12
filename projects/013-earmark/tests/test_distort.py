import unittest

import numpy as np

from earmark.distort import DISTORTIONS, clipped, echo, phone_speaker, speed
from earmark.fingerprint import spectrogram
from earmark.songs import RATE


def tone(freq, secs=1.0):
    t = np.arange(int(secs * RATE)) / RATE
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


class DistortTests(unittest.TestCase):
    def test_phone_speaker_cuts_lows_keeps_mids(self):
        low, mid = phone_speaker(tone(80)), phone_speaker(tone(1000))
        self.assertLess(np.abs(low[RATE // 2:]).max(), 0.05)
        self.assertGreater(np.abs(mid[RATE // 2:]).max(), 0.8)

    def test_echo_repeats_an_impulse(self):
        a = np.zeros(RATE, np.float32)
        a[0] = 1
        out = echo(a, delay_s=0.1, gain=0.5, repeats=2)
        d = int(0.1 * RATE)
        self.assertEqual((out[0], out[d], out[2 * d]), (1.0, 0.5, 0.25))

    def test_clipping_flattens_the_peaks(self):
        out = clipped(tone(440), level=0.3)
        self.assertAlmostEqual(float(np.abs(out).max()), 1.0, places=5)
        self.assertGreater(np.mean(np.abs(out) > 0.99), 0.5)

    def test_speed_shifts_pitch(self):
        before = spectrogram(tone(1000))[:, 5].argmax()
        after = spectrogram(speed(tone(1000), 1.03))[:, 5].argmax()
        self.assertEqual(len(speed(tone(1000), 1.03)), round(RATE / 1.03))
        self.assertEqual(after - before, round(before * 0.03))

    def test_every_distortion_keeps_type(self):
        for name, fn in DISTORTIONS.items():
            with self.subTest(name):
                self.assertEqual(fn(tone(500, 0.5)).dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
