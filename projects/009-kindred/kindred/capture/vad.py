"""Energy-based voice activity detection that cuts audio into utterances.

Older speakers often pause mid-sentence, so the segmenter waits for a long
"hangover" of silence before deciding a turn has ended. Without that, the
companion would interrupt people who are still finding their words.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np


@dataclass
class Segment:
    audio: np.ndarray
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class Segmenter:
    def __init__(self, sample_rate: int = 16000, threshold_db: float = -42.0, hangover_ms: int = 700,
                 min_speech_ms: int = 300, pre_roll_ms: int = 200, max_turn_s: float = 30.0,
                 adapt: bool = True):
        self.sr = sample_rate
        self.threshold_db = threshold_db
        self.hangover = hangover_ms / 1000
        self.min_speech = min_speech_ms / 1000
        self.pre_roll = pre_roll_ms / 1000
        self.max_turn = max_turn_s
        self.adapt = adapt
        self.noise_db = threshold_db - 10
        self.reset()

    def reset(self) -> None:
        self._t = 0.0
        self._buf: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []
        self._speech_s = 0.0
        self._silence_s = 0.0
        self._start = None

    @property
    def in_speech(self) -> bool:
        return self._start is not None

    def _level(self, block: np.ndarray) -> float:
        return 20 * np.log10(np.sqrt(np.mean(block.astype(np.float64) ** 2)) + 1e-9)

    def feed(self, block: np.ndarray) -> Segment | None:
        """Add one block; returns a finished segment when a turn ends."""
        dur = len(block) / self.sr
        level = self._level(block)
        # Track the noise floor slowly, and keep the threshold above it.
        threshold = self.threshold_db
        if self.adapt:
            if self._start is None and level < self.noise_db + 6:
                self.noise_db = 0.98 * self.noise_db + 0.02 * level
            threshold = max(self.threshold_db, self.noise_db + 8)
        loud = level > threshold
        out = None
        if self._start is None:
            self._pre.append(block)
            while sum(len(b) for b in self._pre) / self.sr > self.pre_roll:
                self._pre.pop(0)
            if loud:
                pre = sum(len(b) for b in self._pre) / self.sr
                self._start = self._t + dur - pre
                self._buf = list(self._pre)
                self._pre = []
                self._speech_s = dur
                self._silence_s = 0.0
        else:
            self._buf.append(block)
            if loud:
                self._speech_s += dur
                self._silence_s = 0.0
            else:
                self._silence_s += dur
            turn = self._t + dur - self._start
            if self._silence_s >= self.hangover or turn >= self.max_turn:
                out = self._finish(self._t + dur)
        self._t += dur
        return out

    def _finish(self, end: float) -> Segment | None:
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        start, speech = self._start, self._speech_s
        trailing = int(self._silence_s * self.sr)
        if trailing and trailing < len(audio):
            audio = audio[:-trailing]
            end -= self._silence_s
        self._start, self._buf, self._speech_s, self._silence_s = None, [], 0.0, 0.0
        if speech < self.min_speech:
            return None
        return Segment(audio, start, end)

    def flush(self) -> Segment | None:
        if self._start is None:
            return None
        return self._finish(self._t)

    def segments(self, blocks: Iterable[np.ndarray]) -> Iterator[Segment]:
        for block in blocks:
            seg = self.feed(block)
            if seg is not None:
                yield seg
        last = self.flush()
        if last is not None:
            yield last
