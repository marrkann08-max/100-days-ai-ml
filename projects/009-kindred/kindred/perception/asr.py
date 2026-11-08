"""Speech recognition behind one small interface.

`WhisperTranscriber` runs faster-whisper locally, so the resident's voice
never leaves the machine. `ScriptedTranscriber` returns prepared text and lets
the demo and the tests run the full pipeline without a model download.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)
    language: str = "en"
    confidence: float = 1.0

    def speech_rate_wpm(self, duration_s: float) -> float:
        """Words per minute over the speaking time (first word start to last word end)."""
        count = len(self.words) or len(self.text.split())
        if self.words:
            duration_s = max(0.5, self.words[-1].end - self.words[0].start)
        return float(60.0 * count / duration_s) if duration_s > 0 else 0.0

    def word_gaps(self) -> list[float]:
        return [b.start - a.end for a, b in zip(self.words, self.words[1:])]


class Transcriber(ABC):
    name = "abstract"

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        """Transcribe a mono float32 clip."""


class WhisperTranscriber(Transcriber):
    """faster-whisper (CTranslate2) on CPU or GPU, with word timestamps."""

    def __init__(self, model: str = "base.en", device: str = "cpu"):
        from faster_whisper import WhisperModel

        compute = "int8" if device == "cpu" else "float16"
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.name = f"faster-whisper/{model}"

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != 16000:
            raise ValueError("Whisper expects 16 kHz audio")
        segments, info = self.model.transcribe(
            audio.astype(np.float32), language="en", word_timestamps=True, vad_filter=False,
            # Older speakers pause mid-sentence; a lower threshold keeps quiet words.
            no_speech_threshold=0.5, condition_on_previous_text=False)
        words, texts, probs = [], [], []
        for seg in segments:
            texts.append(seg.text.strip())
            for w in seg.words or []:
                words.append(Word(w.word.strip(), w.start, w.end, w.probability))
                probs.append(w.probability)
        return Transcript(" ".join(t for t in texts if t), words, info.language,
                          float(np.mean(probs)) if probs else 0.0)


class ScriptedTranscriber(Transcriber):
    """Returns queued lines in order; used by the demo and tests."""

    name = "scripted"

    def __init__(self, lines: list[str] | None = None):
        self.lines = list(lines or [])

    def push(self, text: str) -> None:
        self.lines.append(text)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        text = self.lines.pop(0) if self.lines else ""
        duration = len(audio) / sample_rate if sample_rate else 0.0
        tokens = text.split()
        step = duration / max(1, len(tokens))
        words = [Word(t, i * step, (i + 0.8) * step) for i, t in enumerate(tokens)]
        return Transcript(text, words)
