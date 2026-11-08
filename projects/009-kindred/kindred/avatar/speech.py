"""Speech output and lip-sync.

`Pyttsx3Speaker` uses the operating system's offline voices (SAPI5 on Windows,
NSSpeechSynthesizer on macOS, eSpeak on Linux). `TextOnlySpeaker` produces no
audio but still gives a duration, for captions-only setups and tests.

Lip-sync is driven by the audio itself. Loudness opens the jaw, and the
spectral centroid separates rounded vowels (o, u: low centroid, lips forward)
from spread ones (e, i: high centroid, lips wide). It works with any voice,
including a family member's live voice in puppet mode.
"""

from __future__ import annotations

import os
import re
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from kindred.capture.sources import read_wav, resample

TRACK_FPS = 100


@dataclass
class Utterance:
    text: str
    audio: np.ndarray | None        # mono float32, or None for text-only
    sample_rate: int
    duration_s: float
    track: np.ndarray                # (frames, 3): jawOpen, mouthFunnel, mouthSmile at TRACK_FPS


class Speaker(ABC):
    name = "abstract"

    @abstractmethod
    def say(self, text: str) -> Utterance:
        """Synthesise text and compute its lip-sync track."""


class Pyttsx3Speaker(Speaker):
    name = "pyttsx3"

    def __init__(self, rate_wpm: int = 140, voice_hint: str = "", sample_rate: int = 22050):
        self.rate = rate_wpm          # slower than default: easier to follow
        self.voice_hint = voice_hint.lower()
        self.sample_rate = sample_rate

    def say(self, text: str) -> Utterance:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        if self.voice_hint:
            for voice in engine.getProperty("voices"):
                if self.voice_hint in (voice.name or "").lower():
                    engine.setProperty("voice", voice.id)
                    break
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            engine.save_to_file(text, path)
            engine.runAndWait()
            audio, sr = read_wav(path)
        finally:
            engine.stop()
            os.unlink(path)
        return Utterance(text, audio, sr, len(audio) / sr, track_from_audio(audio, sr))


class TextOnlySpeaker(Speaker):
    name = "text-only"

    def say(self, text: str) -> Utterance:
        track = track_from_text(text)
        return Utterance(text, None, 0, len(track) / TRACK_FPS, track)


def _smooth(x: np.ndarray, attack: float, release: float) -> np.ndarray:
    out = np.empty_like(x)
    y = 0.0
    for i, v in enumerate(x):
        k = attack if v > y else release
        y += k * (v - y)
        out[i] = y
    return out


def track_from_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Jaw, funnel and smile weights at 100 fps from a speech waveform."""
    audio = resample(np.asarray(audio, dtype=np.float32), sr, 16000)
    sr = 16000
    hop, size = sr // TRACK_FPS, sr // 40
    n = max(1, len(audio) // hop)
    padded = np.pad(audio, (0, size + n * hop - len(audio)))
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    frames = padded[idx] * np.hanning(size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    ref = np.percentile(rms[rms > 0], 95) if np.any(rms > 0) else 1.0
    level = np.clip(rms / (ref + 1e-9), 0, 1)
    spectrum = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(size, 1 / sr)
    centroid = (spectrum * freqs).sum(axis=1) / (spectrum.sum(axis=1) + 1e-9)
    jaw = _smooth(np.clip(level ** 0.8 * 0.7, 0, 0.7), 0.6, 0.25)
    voiced = level > 0.15
    funnel = _smooth(np.where(voiced, np.clip((1200 - centroid) / 800, 0, 1) * 0.6, 0), 0.4, 0.2)
    smile = _smooth(np.where(voiced, np.clip((centroid - 2200) / 1500, 0, 1) * 0.4, 0), 0.4, 0.2)
    return np.c_[jaw, funnel, smile].astype(np.float32)


VOWELS = re.compile(r"[aeiouy]+")


def track_from_text(text: str, syllables_per_s: float = 4.0) -> np.ndarray:
    """A plausible lip-sync track when there is no audio: one jaw cycle per syllable."""
    groups = []
    for word in re.findall(r"[a-z']+|[.,?!]", text.lower()):
        if word in ".?!":
            groups.append(("pause", 0.35))
        elif word == ",":
            groups.append(("pause", 0.18))
        else:
            groups.extend((v, 1 / syllables_per_s) for v in VOWELS.findall(word) or ["a"])
    frames = []
    for vowel, dur in groups:
        n = max(1, int(dur * TRACK_FPS))
        if vowel == "pause":
            frames.extend([(0.0, 0.0, 0.0)] * n)
            continue
        shape = np.sin(np.linspace(0, np.pi, n)) ** 0.8
        rounded = 0.5 if vowel[0] in "ou" else 0.0
        spread = 0.3 if vowel[0] in "ei" else 0.0
        jaw = 0.55 if vowel[0] == "a" else 0.4
        frames.extend(zip(shape * jaw, shape * rounded, shape * spread))
    frames.extend([(0.0, 0.0, 0.0)] * 10)
    return np.array(frames, dtype=np.float32)


def play(audio: np.ndarray, sample_rate: int) -> None:
    """Start playback without blocking (no-op if there is no output device)."""
    try:
        import sounddevice as sd

        sd.play(audio, sample_rate)
    except Exception:  # noqa: BLE001 - speech output is best effort; captions still show
        pass
