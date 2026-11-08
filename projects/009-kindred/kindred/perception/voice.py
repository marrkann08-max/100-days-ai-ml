"""Acoustic features of one utterance, computed with NumPy only.

These are the kinds of measures speech-and-language research on dementia
looks at: how fast someone speaks, how much of their turn is silence, and how
much their pitch varies (flat prosody). They are descriptive signals for a care
team to look at over time, not a diagnosis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

FRAME_MS = 25
HOP_MS = 10


@dataclass
class VoiceFeatures:
    duration_s: float
    loudness_db: float          # mean frame RMS in dBFS over voiced frames
    pitch_hz: float             # median F0 over voiced frames (0 if none)
    pitch_var_st: float         # F0 standard deviation in semitones (prosody)
    pause_ratio: float          # share of the turn that is silence
    long_pauses: int            # silences longer than 1 s inside the turn
    speech_rate_wpm: float = 0.0  # filled in once the transcript is known

    def to_dict(self) -> dict:
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(self).items()}


def frames(signal: np.ndarray, sr: int) -> np.ndarray:
    size, hop = int(sr * FRAME_MS / 1000), int(sr * HOP_MS / 1000)
    if len(signal) < size:
        signal = np.pad(signal, (0, size - len(signal)))
    count = 1 + (len(signal) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return signal[idx]


def rms_db(frames_: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(frames_ ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def pitch_autocorr(frame: np.ndarray, sr: int, fmin: float = 70, fmax: float = 400) -> float:
    """F0 of one frame by normalised autocorrelation; 0 when unvoiced."""
    x = frame - frame.mean()
    if not np.any(x):
        return 0.0
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    corr /= corr[0] + 1e-12
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(corr) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(corr[lo:hi]))
    if corr[lag] < 0.45:
        return 0.0
    # Parabolic interpolation around the peak for sub-sample precision.
    if 0 < lag < len(corr) - 1:
        a, b, c = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = a - 2 * b + c
        if denom:
            lag = lag + 0.5 * (a - c) / denom
    return sr / lag


def analyse(signal: np.ndarray, sr: int, silence_db: float = -42.0) -> VoiceFeatures:
    signal = np.asarray(signal, dtype=np.float64)
    f = frames(signal, sr)
    db = rms_db(f)
    voiced = db > silence_db
    hop_s = HOP_MS / 1000
    duration = len(signal) / sr

    # Silent runs inside the turn (leading/trailing silence is not a pause).
    long_pauses, silent_inside = 0, 0
    if voiced.any():
        first, last = np.argmax(voiced), len(voiced) - 1 - np.argmax(voiced[::-1])
        run = 0
        for v in voiced[first:last + 1]:
            if not v:
                run += 1
                silent_inside += 1
            else:
                if run * hop_s >= 1.0:
                    long_pauses += 1
                run = 0
    pause_ratio = silent_inside * hop_s / duration if duration else 0.0

    # Pitch on a subset of loud frames keeps this fast for long turns.
    loud = np.nonzero(voiced)[0][::3]
    f0 = np.array([pitch_autocorr(f[i], sr) for i in loud])
    f0 = f0[f0 > 0]
    pitch = float(np.median(f0)) if len(f0) else 0.0
    pitch_var = float(np.std(12 * np.log2(f0 / pitch))) if len(f0) > 2 else 0.0
    loudness = float(db[voiced].mean()) if voiced.any() else float(db.mean())
    return VoiceFeatures(duration, loudness, pitch, pitch_var, min(1.0, pause_ratio), long_pauses)
