import math
import unittest

import numpy as np

from kindred.capture.sources import ArraySource, read_wav, resample, to_wav_bytes
from kindred.capture.vad import Segmenter
from kindred.perception import voice
from kindred.perception.asr import ScriptedTranscriber, Transcript, Word
from kindred.perception.face import FaceObservation, head_angles

SR = 16000


def tone(seconds, freq=180.0, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), np.float32)


class VadTests(unittest.TestCase):
    def test_two_utterances_separated_by_long_silence(self):
        signal = np.concatenate([silence(0.5), tone(1.0), silence(1.5), tone(0.8), silence(1.0)])
        segs = list(Segmenter(SR, hangover_ms=700).segments(ArraySource(signal).blocks()))
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start_s, 0.5, delta=0.25)
        self.assertAlmostEqual(segs[0].duration_s, 1.0, delta=0.3)
        self.assertAlmostEqual(segs[1].start_s, 3.0, delta=0.25)

    def test_short_pause_does_not_split_a_turn(self):
        # Older speakers pause mid-sentence; a 0.4 s gap must not end the turn.
        signal = np.concatenate([silence(0.3), tone(0.7), silence(0.4), tone(0.7), silence(1.0)])
        segs = list(Segmenter(SR, hangover_ms=700).segments(ArraySource(signal).blocks()))
        self.assertEqual(len(segs), 1)

    def test_clicks_are_ignored(self):
        signal = np.concatenate([silence(0.5), tone(0.06), silence(1.5)])
        self.assertEqual(list(Segmenter(SR, min_speech_ms=300).segments(ArraySource(signal).blocks())), [])


class VoiceTests(unittest.TestCase):
    def test_pitch_of_a_harmonic_tone(self):
        t = np.arange(int(0.5 * SR)) / SR
        sig = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in (1, 2, 3)) * 0.2
        f = voice.analyse(sig, SR)
        self.assertAlmostEqual(f.pitch_hz, 150, delta=4)
        self.assertLess(f.pitch_var_st, 0.5)

    def test_pause_ratio_and_long_pauses(self):
        sig = np.concatenate([tone(1.0), silence(1.5), tone(1.0)])
        f = voice.analyse(sig, SR)
        self.assertAlmostEqual(f.pause_ratio, 1.5 / 3.5, delta=0.05)
        self.assertEqual(f.long_pauses, 1)
        self.assertAlmostEqual(f.duration_s, 3.5, places=2)


class AudioIoTests(unittest.TestCase):
    def test_wav_round_trip_and_resample(self):
        import os
        import tempfile

        sig = tone(0.25)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with open(path, "wb") as f:
            f.write(to_wav_bytes(sig, SR))
        back, sr = read_wav(path)
        os.unlink(path)
        self.assertEqual(sr, SR)
        np.testing.assert_allclose(back, sig, atol=1e-3)
        self.assertEqual(len(resample(sig, SR, 8000)), len(sig) // 2)


class AsrTests(unittest.TestCase):
    def test_speech_rate_uses_word_timestamps(self):
        words = [Word(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate("one two three four five".split())]
        transcript = Transcript("one two three four five", words)
        self.assertAlmostEqual(transcript.speech_rate_wpm(10.0), 60 * 5 / 2.4, places=3)
        self.assertEqual(len(transcript.word_gaps()), 4)

    def test_scripted_transcriber_returns_lines_in_order(self):
        asr = ScriptedTranscriber(["hello", "goodbye"])
        self.assertEqual(asr.transcribe(silence(1), SR).text, "hello")
        self.assertEqual(asr.transcribe(silence(1), SR).text, "goodbye")
        self.assertEqual(asr.transcribe(silence(1), SR).text, "")


class FaceTests(unittest.TestCase):
    def test_head_angles_from_rotation_matrices(self):
        yaw = math.radians(20)
        m = np.eye(4)
        m[:3, :3] = [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]
        y, p, r = head_angles(m)
        self.assertAlmostEqual(y, 20, places=4)
        self.assertAlmostEqual(p, 0, places=4)
        self.assertAlmostEqual(r, 0, places=4)

    def test_observation_maps_to_rig_and_attention(self):
        obs = FaceObservation(True, {"jawOpen": 0.5, "eyeLookOutLeft": 0.2}, (5, 3, 0))
        self.assertEqual(obs.rig_weights()["jawOpen"], 0.5)
        self.assertTrue(obs.gaze_on_screen)
        self.assertFalse(FaceObservation(True, {}, (45, 0, 0)).gaze_on_screen)
        self.assertFalse(FaceObservation(False).gaze_on_screen)


if __name__ == "__main__":
    unittest.main()
