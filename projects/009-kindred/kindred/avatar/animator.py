"""Procedural animation: everything that makes the face feel alive.

The animator mixes several layers into one pose per frame:

1. idle: natural blinking, breathing and a slow, small drift of the head;
2. expression: a warm base smile, softened or concerned to match the mood;
3. speech: the lip-sync track of the current utterance;
4. listening: a small nod when the resident finishes speaking (backchannel);
5. puppet: a live face from the camera, which overrides the face when present.

Every method is thread-safe: capture, dialogue and the render loop run on
different threads.
"""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from kindred.avatar.speech import TRACK_FPS
from kindred.avatar.topology import BLENDSHAPES

EXPRESSIONS = {
    "happy": {"mouthSmileLeft": 0.45, "mouthSmileRight": 0.45},
    "content": {"mouthSmileLeft": 0.3, "mouthSmileRight": 0.3},
    "neutral": {"mouthSmileLeft": 0.18, "mouthSmileRight": 0.18},
    "sad": {"browInnerUp": 0.55, "mouthSmileLeft": 0.05, "mouthSmileRight": 0.05},
    "anxious": {"browInnerUp": 0.45, "mouthSmileLeft": 0.12, "mouthSmileRight": 0.12},
    "confused": {"browInnerUp": 0.3, "mouthSmileLeft": 0.15, "mouthSmileRight": 0.15},
    "angry": {"browInnerUp": 0.4},
    "tired": {"mouthSmileLeft": 0.12, "mouthSmileRight": 0.12, "eyeBlinkLeft": 0.15, "eyeBlinkRight": 0.15},
}
# The companion mirrors gently: when the resident is sad, it looks caring, not sad.
MIRROR = {"happy": "happy", "content": "content", "sad": "sad", "anxious": "anxious",
          "confused": "confused", "angry": "anxious", "tired": "content", "neutral": "neutral"}


@dataclass
class Pose:
    t: float
    weights: dict[str, float] = field(default_factory=dict)
    head: tuple[float, float, float] = (0.0, 0.0, 0.0)
    speaking: bool = False


class Animator:
    def __init__(self, seed: int | None = None, clock=time.monotonic):
        self.clock = clock
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        t = clock()
        self._next_blink = t + self.rng.uniform(1.0, 3.0)
        self._blink_start = -10.0
        self._expression = dict(EXPRESSIONS["neutral"])
        self._target = dict(EXPRESSIONS["neutral"])
        self._track: np.ndarray | None = None
        self._track_start = 0.0
        self._nod_start = -10.0
        self._puppet: dict[str, float] = {}
        self._puppet_head = (0.0, 0.0, 0.0)
        self._puppet_time = -10.0
        self._last = t

    # ------------------------------------------------------------------ inputs
    def set_mood(self, emotion: str) -> None:
        with self._lock:
            self._target = dict(EXPRESSIONS.get(MIRROR.get(emotion, "neutral"), EXPRESSIONS["neutral"]))

    def speak(self, track: np.ndarray, start: float | None = None) -> None:
        with self._lock:
            self._track = track
            self._track_start = self.clock() if start is None else start

    def nod(self) -> None:
        with self._lock:
            self._nod_start = self.clock()

    def puppet(self, weights: dict[str, float], head: tuple[float, float, float]) -> None:
        with self._lock:
            alpha = 0.6       # light smoothing: removes tracking jitter, keeps it responsive
            for k in BLENDSHAPES:
                prev = self._puppet.get(k, weights.get(k, 0.0))
                self._puppet[k] = prev + alpha * (weights.get(k, 0.0) - prev)
            ph = self._puppet_head
            self._puppet_head = tuple(p + alpha * (h - p) for p, h in zip(ph, head))
            self._puppet_time = self.clock()

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking(self.clock())

    def _speaking(self, now: float) -> bool:
        return self._track is not None and (now - self._track_start) * TRACK_FPS < len(self._track)

    # ------------------------------------------------------------------ output
    def pose(self, now: float | None = None) -> Pose:
        now = self.clock() if now is None else now
        with self._lock:
            dt = max(0.0, min(0.1, now - self._last))
            self._last = now
            w = {k: 0.0 for k in BLENDSHAPES}

            # expression, eased toward its target
            k = 1 - math.exp(-dt / 0.4)
            for name in set(self._expression) | set(self._target):
                cur = self._expression.get(name, 0.0)
                self._expression[name] = cur + k * (self._target.get(name, 0.0) - cur)
            for name, value in self._expression.items():
                w[name] = value

            # blinking: 150 ms close-open, every 2.5-6 s, sometimes a double blink
            if now >= self._next_blink:
                self._blink_start = now
                self._next_blink = now + (0.35 if self.rng.random() < 0.12 else self.rng.uniform(2.5, 6.0))
            phase = (now - self._blink_start) / 0.15
            blink = math.sin(math.pi * phase) if 0 <= phase <= 1 else 0.0
            w["eyeBlinkLeft"] = max(w["eyeBlinkLeft"], blink)
            w["eyeBlinkRight"] = max(w["eyeBlinkRight"], blink)

            # head: breathing and slow drift, plus a nod after the resident speaks
            yaw = 2.5 * math.sin(now * 0.31) + 1.2 * math.sin(now * 0.73 + 1.0)
            pitch = 0.8 * math.sin(now * 2 * math.pi * 0.22) + 1.0 * math.sin(now * 0.41 + 2.0)
            roll = 1.2 * math.sin(now * 0.27 + 0.5)
            nod_phase = (now - self._nod_start) / 0.7
            if 0 <= nod_phase <= 1:
                pitch -= 5.0 * math.sin(math.pi * nod_phase)

            # speech
            speaking = self._speaking(now)
            if speaking:
                i = int((now - self._track_start) * TRACK_FPS)
                jaw, funnel, smile = self._track[i]
                w["jawOpen"] = max(w["jawOpen"], float(jaw))
                w["mouthFunnel"] = float(funnel)
                w["mouthPucker"] = float(funnel) * 0.4
                w["mouthSmileLeft"] = max(w["mouthSmileLeft"], float(smile))
                w["mouthSmileRight"] = max(w["mouthSmileRight"], float(smile))
                yaw += 1.5 * math.sin(now * 1.7)
                pitch += 1.0 * float(jaw)

            # puppet override while a live face is being tracked
            head = (yaw, pitch, roll)
            if now - self._puppet_time < 0.5:
                for name in BLENDSHAPES:
                    w[name] = self._puppet.get(name, 0.0)
                head = self._puppet_head

            for name in w:
                w[name] = float(min(1.0, max(0.0, w[name])))
            return Pose(now, w, head, speaking)
