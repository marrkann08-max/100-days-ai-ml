"""Affect: how the person seems to feel, from their words and their face.

Two independent signals are fused:

- text: a small valence lexicon with negation, plus distress and help-request
  patterns written for this setting ("I want to go home", "where am I");
- face: MediaPipe blendshapes averaged over the turn (smile vs. frown and
  lowered brows).

Distress and help requests raise caregiver alerts. They are deliberately
sensitive: a false alarm costs a caregiver a glance, a missed one costs much more.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from kindred.analysis.language import tokens

POSITIVE = {
    "good", "great", "lovely", "nice", "happy", "glad", "love", "loved", "beautiful", "wonderful",
    "fun", "laugh", "laughed", "enjoy", "enjoyed", "fine", "pretty", "sweet", "kind", "favourite",
    "favorite", "best", "proud", "warm", "delicious", "grand", "gorgeous", "thank", "thanks", "yes",
    "peaceful", "lucky", "smile", "dance", "danced", "sing", "sang", "garden", "friends",
}
NEGATIVE = {
    "bad", "sad", "angry", "upset", "awful", "terrible", "hate", "scared", "afraid", "frightened",
    "worried", "lonely", "alone", "lost", "tired", "sick", "hurt", "hurts", "pain", "cold", "cry",
    "crying", "miss", "missed", "confused", "horrible", "wrong", "stupid", "useless", "nobody",
}
NEGATIONS = {"not", "no", "never", "don't", "didn't", "isn't", "wasn't", "can't", "won't", "nothing"}

DISTRESS = [
    r"\b(i )?want(s)? to go home\b", r"\bwhere am i\b", r"\bwho are you\b", r"\bleave me alone\b",
    r"\bi'?m (so |very |really )?(scared|frightened|afraid|lost|confused|lonely)\b",
    r"\bwhere(?:'s| is) my (mother|mom|mum|father|dad|husband|wife|son|daughter)\b",
    r"\bi don'?t know where\b", r"\bget me out\b", r"\bnobody (comes|visits|cares)\b",
]
HELP = [
    r"\bhelp me\b", r"\bi need (some )?help\b", r"\b(call|get) (the |a )?(nurse|doctor|someone)\b",
    r"\bi(?:'ve| have)? fell\b", r"\bi(?:'ve| have) fallen\b", r"\bit hurts\b", r"\bin pain\b",
    r"\bcan'?t breathe\b", r"\bchest pain\b",
]
_DISTRESS = [re.compile(p) for p in DISTRESS]
_HELP = [re.compile(p) for p in HELP]


@dataclass
class AffectReading:
    valence: float = 0.0                # -1 (negative) .. +1 (positive)
    text_valence: float = 0.0
    face_valence: float | None = None
    distress: bool = False
    help_request: bool = False
    cues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("valence", "text_valence", "face_valence"):
            if d[k] is not None:
                d[k] = round(d[k], 3)
        return d


def text_valence(text: str) -> float:
    words = tokens(text)
    score, hits = 0.0, 0
    for i, w in enumerate(words):
        polarity = 1 if w in POSITIVE else -1 if w in NEGATIVE else 0
        if not polarity:
            continue
        if any(prev in NEGATIONS for prev in words[max(0, i - 2):i]):
            polarity = -polarity * 0.7
        score += polarity
        hits += 1
    if not hits:
        return 0.0
    return max(-1.0, min(1.0, score / hits * min(1.0, hits / 2)))


def face_valence(blendshapes: dict[str, float]) -> float:
    smile = (blendshapes.get("mouthSmileLeft", 0) + blendshapes.get("mouthSmileRight", 0)) / 2
    frown = (blendshapes.get("mouthFrownLeft", 0) + blendshapes.get("mouthFrownRight", 0)) / 2
    brow = (blendshapes.get("browDownLeft", 0) + blendshapes.get("browDownRight", 0)) / 2
    return max(-1.0, min(1.0, 1.6 * smile - 1.2 * frown - 0.8 * brow))


def read(text: str, face: dict[str, float] | None = None) -> AffectReading:
    lowered = text.lower()
    reading = AffectReading(text_valence=text_valence(text))
    for pattern in _DISTRESS:
        if pattern.search(lowered):
            reading.distress = True
            reading.cues.append(f"distress: '{pattern.search(lowered).group(0)}'")
    for pattern in _HELP:
        if pattern.search(lowered):
            reading.help_request = True
            reading.cues.append(f"help: '{pattern.search(lowered).group(0)}'")
    if face:
        reading.face_valence = face_valence(face)
        reading.valence = 0.6 * reading.text_valence + 0.4 * reading.face_valence
    else:
        reading.valence = reading.text_valence
    if reading.distress:
        reading.valence = min(reading.valence, -0.5)
    return reading
