import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from earmark.songs import RATE, library

ROOT = Path(__file__).resolve().parent.parent


def write(path, audio, rate, chans):
    data = np.repeat(audio[:, None], chans, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(chans)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((data * 30000).astype("<i2").tobytes())


class IdentifyTests(unittest.TestCase):
    def test_names_a_stereo_44k_recording(self):
        title, song = next(iter(library().items()))
        clip = song[5 * RATE:9 * RATE]
        clip44 = resample_poly(clip, 44100, RATE)       # a phone records at 44.1 kHz
        clip44 /= np.abs(clip44).max()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            write(path, clip44, 44100, 2)
            out = subprocess.run([sys.executable, "-m", "earmark", "identify", str(path)], cwd=ROOT,
                                 capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(f": {title} at 5.0s", out.stdout)


if __name__ == "__main__":
    unittest.main()
