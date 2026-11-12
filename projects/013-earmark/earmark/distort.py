"""Real-world damage a clip goes through between a speaker and a microphone."""
import numpy as np
from scipy.signal import butter, resample, sosfilt

from .songs import RATE


def phone_speaker(audio):
    """Band-pass 300 Hz - 3.4 kHz, like a phone call or a tiny speaker."""
    sos = butter(4, [300, 3400], btype="band", fs=RATE, output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def echo(audio, delay_s=0.12, gain=0.5, repeats=3):
    """A room that bounces the sound back a few times."""
    out = audio.astype(np.float32).copy()
    d = int(delay_s * RATE)
    for k in range(1, repeats + 1):
        out[k * d:] += gain ** k * audio[:len(audio) - k * d]
    return out


def clipped(audio, level=0.3):
    """Turned up until it distorts: everything louder than level is cut flat."""
    peak = np.abs(audio).max() or 1.0
    return (np.clip(audio / peak, -level, level) / level).astype(np.float32)


def speed(audio, factor):
    """Played faster (factor > 1) or slower, which shifts pitch and tempo together, like a DJ nudge."""
    return resample(audio, int(round(len(audio) / factor))).astype(np.float32)


DISTORTIONS = {
    "none": lambda a: a,
    "quiet (-30 dB)": lambda a: a * 10 ** (-30 / 20),
    "phone speaker": phone_speaker,
    "echo": echo,
    "clipped": clipped,
    "1% faster": lambda a: speed(a, 1.01),
    "3% faster": lambda a: speed(a, 1.03),
}
