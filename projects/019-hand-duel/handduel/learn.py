"""The two learners.

GestureReader: k-nearest neighbours on hand-pose features, written from
scratch. You record a few seconds of each gesture; to classify a new pose it
finds the 5 most similar recorded poses and takes a distance-weighted vote.

Opponent: predicts your next rock/paper/scissors throw from your history and
plays what beats it. It keeps frequency tables for the last 1, 2 and 3 of your
throws (and the round results) and trusts whichever table has been predicting
you best lately. People are bad at being random, so it usually finds something.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .features import features

MOVES = ["rock", "paper", "scissors"]
BEATS = {"rock": "paper", "paper": "scissors", "scissors": "rock"}   # BEATS[x] wins against x


class GestureReader:
    def __init__(self, k=5):
        self.k = k
        self.x, self.y = [], []

    def add(self, landmarks, label, left_hand=False):
        self.x.append(features(landmarks, left_hand))
        self.y.append(label)

    def labels(self):
        return sorted(set(self.y))

    def predict(self, landmarks, left_hand=False):
        """(label, confidence) or (None, 0) if nothing is recorded yet."""
        if not self.x:
            return None, 0.0
        f = features(landmarks, left_hand)
        d = np.linalg.norm(np.array(self.x) - f, axis=1)
        nearest = np.argsort(d)[: self.k]
        votes = defaultdict(float)
        for i in nearest:
            votes[self.y[i]] += 1.0 / (d[i] + 1e-3)
        label = max(votes, key=votes.get)
        return label, votes[label] / sum(votes.values())

    def save(self, path):
        Path(path).write_text(json.dumps({"x": [list(map(float, v)) for v in self.x], "y": self.y}))

    def load(self, path):
        data = json.loads(Path(path).read_text())
        self.x = [np.array(v) for v in data["x"]]
        self.y = data["y"]
        return self


class Opponent:
    ORDERS = (1, 2, 3)

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.history = []                        # (yours, mine) per round
        self.tables = {n: defaultdict(Counter) for n in self.ORDERS}
        self.scores = {n: 0.0 for n in self.ORDERS}
        self.pending = {}                        # what each table predicted for this round

    def _context(self, n):
        if len(self.history) < n:
            return None
        return tuple(self.history[-n:])

    def predict_human(self):
        """Most likely next human throw, or None while it has nothing to go on."""
        self.pending = {}
        for n in self.ORDERS:
            ctx = self._context(n)
            if ctx is not None and self.tables[n][ctx]:
                self.pending[n] = self.tables[n][ctx].most_common(1)[0][0]
        if not self.pending:
            return None
        best = max(self.pending, key=lambda n: (self.scores[n], n))
        return self.pending[best]

    def choose(self):
        guess = self.predict_human()
        if guess is None or self.rng.random() < 0.05:            # a little randomness keeps it unexploitable
            return MOVES[int(self.rng.integers(3))]
        return BEATS[guess]

    def observe(self, human, mine):
        for n, guess in self.pending.items():
            self.scores[n] = 0.9 * self.scores[n] + (1.0 if guess == human else -0.5)
        for n in self.ORDERS:
            ctx = self._context(n)
            if ctx is not None:
                self.tables[n][ctx][human] += 1
        self.history.append((human, mine))


def result(human, ai):
    if human == ai:
        return "draw"
    return "win" if BEATS[ai] == human else "lose"
