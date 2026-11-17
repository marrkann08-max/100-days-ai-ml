"""A character n-gram language model with interpolated Kneser-Ney smoothing.

It predicts the next character from the previous n-1 characters by counting.
Long contexts are precise but rarely seen; short ones are vague but always
available. Kneser-Ney blends every order from longest to shortest, and uses a
clever count for the short ones: not "how often does this character appear"
but "after how many *different* contexts does it appear". A character that
only ever follows one context ("q" -> "u") shouldn't get much weight on its own.
"""
import math
from collections import Counter, defaultdict

import numpy as np

DISCOUNT = 0.75
BOS = "\x02"


class CharModel:
    def __init__(self, order=6, discount=DISCOUNT):
        self.order = order
        self.discount = discount
        self.counts = [defaultdict(Counter) for _ in range(order)]   # counts[k][context of length k][char]
        self.vocab = []

    def fit(self, text):
        text = BOS * (self.order - 1) + text
        self.vocab = sorted(set(text) - {BOS})
        n = self.order
        for i in range(n - 1, len(text)):
            ch = text[i]
            self.counts[n - 1][text[i - n + 1:i]][ch] += 1
        # Lower orders use continuation counts: number of distinct longer contexts each (context, char) follows.
        for k in range(n - 1, 0, -1):
            for ctx, chars in self.counts[k].items():
                for ch in chars:
                    self.counts[k - 1][ctx[1:]][ch] += 1
        self._cache = {}
        return self

    def distribution(self, context):
        """Probability of every vocab character after `context`, as a dict."""
        context = (BOS * self.order + context)[-(self.order - 1):] if self.order > 1 else ""
        if context in self._cache:
            return self._cache[context]
        v = len(self.vocab)
        probs = {ch: 1.0 / v for ch in self.vocab}                     # order "-1": uniform
        for k in range(0, self.order):
            ctx = context[len(context) - k:] if k else ""
            chars = self.counts[k].get(ctx)
            if not chars:
                continue
            total = sum(chars.values())
            backoff = self.discount * len(chars) / total
            new = {ch: backoff * p for ch, p in probs.items()}
            for ch, c in chars.items():
                new[ch] = new.get(ch, 0.0) + max(c - self.discount, 0) / total
            probs = new
        if len(self._cache) < 200_000:
            self._cache[context] = probs
        return probs

    def bits_per_char(self, text):
        """Average surprise in bits on unseen text (lower = better; 8 = random byte)."""
        total, n = 0.0, 0
        padded = BOS * (self.order - 1) + text
        floor = 1e-6
        for i in range(self.order - 1, len(padded)):
            p = self.distribution(padded[:i]).get(padded[i], floor)
            total -= math.log2(max(p, floor))
            n += 1
        return total / max(n, 1)

    def line_surprise(self, text):
        """[(line number, bits per character, line)] for every non-blank line, most surprising first.

        Each line is scored with the real text before it as context, so the
        model knows where it is (indentation, inside a string, and so on).
        Typos and unusual code stand out because the model didn't expect them.
        """
        floor = 1e-6
        out = []
        start = 0
        for number, line in enumerate(text.split("\n"), 1):
            if line.strip():
                bits = 0.0
                for i in range(start, start + len(line)):
                    p = self.distribution(text[max(0, i - self.order):i]).get(text[i], floor)
                    bits -= math.log2(max(p, floor))
                out.append((number, bits / len(line), line))
            start += len(line) + 1
        return sorted(out, key=lambda r: -r[1])

    def generate(self, prompt="", length=400, temperature=0.8, seed=None):
        rng = np.random.default_rng(seed)
        out = prompt
        for _ in range(length):
            dist = self.distribution(out)
            chars = list(dist)
            p = np.array([dist[c] for c in chars])
            if temperature <= 0.01:
                out += chars[int(np.argmax(p))]
                continue
            logits = np.log(p + 1e-12) / temperature
            p = np.exp(logits - logits.max())
            out += chars[int(rng.choice(len(chars), p=p / p.sum()))]
        return out
