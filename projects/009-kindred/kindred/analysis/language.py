"""Linguistic markers of one utterance.

Word-finding difficulty (fillers, vague words like "thing"), lower lexical
diversity and repeating the same question are commonly reported in the
conversational speech of people living with dementia. Here they are tracked
as descriptive, per-person trends for the care team. One conversation proves
nothing; a sustained change from the person's own baseline is worth a look.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

WORD = re.compile(r"[a-z']+")

FILLERS = {"um", "uh", "er", "erm", "hmm", "ah", "uhm", "mm"}
FILLER_PHRASES = ("you know", "i mean", "sort of", "kind of")
VAGUE = {"thing", "things", "stuff", "thingy", "whatsit", "whatchamacallit", "something",
         "somebody", "someone", "somewhere", "whatever", "whatnot"}
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "i", "you", "he", "she", "it", "we", "they", "me", "my",
    "your", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did", "to", "of", "in",
    "on", "at", "for", "with", "that", "this", "there", "here", "so", "just", "oh", "well", "yes",
    "no", "not", "what", "where", "when", "who", "how", "why", "can", "could", "would", "will",
    "have", "has", "had", "it's", "i'm", "that's", "don't", "now", "then", "very", "really",
} | FILLERS
QUESTION_START = ("what", "where", "when", "who", "why", "how", "is", "are", "do", "does", "did",
                  "can", "could", "will", "would", "have", "has")


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS and len(t) > 1}


def mattr(words: list[str], window: int = 20) -> float:
    """Moving-average type-token ratio: lexical diversity that does not shrink with length."""
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    ratios = [len(set(words[i:i + window])) / window for i in range(len(words) - window + 1)]
    return sum(ratios) / len(ratios)


def is_question(text: str) -> bool:
    t = text.strip().lower()
    return t.endswith("?") or t.startswith(QUESTION_START)


def similarity(a: str, b: str) -> float:
    """Overlap coefficient of content words: |A & B| / min(|A|, |B|).

    Unlike Jaccard, it scores "Is it Sunday today?" as a full repeat of
    "Oh hello dear. Is it Sunday today?", which is how repetition really sounds.
    """
    sa, sb = content_words(a), content_words(b)
    if not sa or not sb:
        return 1.0 if tokens(a) == tokens(b) and tokens(a) else 0.0
    return len(sa & sb) / min(len(sa), len(sb))


@dataclass
class LanguageFeatures:
    words: int
    type_token_ratio: float
    fillers: int
    vague_words: int
    question: bool
    repeats_turn: int | None = None        # index of the earlier turn this one repeats
    repeat_similarity: float = 0.0
    cues: list[str] = field(default_factory=list)

    @property
    def filler_rate(self) -> float:
        return self.fillers / self.words if self.words else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["filler_rate"] = round(self.filler_rate, 3)
        d["type_token_ratio"] = round(self.type_token_ratio, 3)
        d["repeat_similarity"] = round(self.repeat_similarity, 3)
        return d


def analyse(text: str, earlier: list[str] | None = None, repeat_threshold: float = 0.75) -> LanguageFeatures:
    words = tokens(text)
    lowered = " ".join(words)
    fillers = sum(w in FILLERS for w in words) + sum(lowered.count(p) for p in FILLER_PHRASES)
    vague = sum(w in VAGUE for w in words)
    features = LanguageFeatures(len(words), mattr(words), fillers, vague, is_question(text))
    for i, prev in reversed(list(enumerate(earlier or []))):
        s = similarity(text, prev)
        if s >= repeat_threshold and len(content_words(text)) >= 2:
            features.repeats_turn, features.repeat_similarity = i, s
            features.cues.append("repeated question" if features.question else "repeated statement")
            break
    if vague >= 2:
        features.cues.append("word-finding (vague words)")
    if features.words and features.filler_rate > 0.15:
        features.cues.append("many fillers")
    return features
