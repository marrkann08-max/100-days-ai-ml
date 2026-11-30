"""The text: text8, the first 100 MB of English Wikipedia, cleaned to lowercase words.

It's the standard corpus for small word2vec experiments (Mikolov's own demo
script trains on it). It is downloaded once into data/ (31 MB zipped).

Vocabulary: words seen at least `min_count` times, most frequent first, so id 0
is "the". Subsampling (Mikolov et al., 2013) randomly drops very frequent words
while training: a word with frequency f is kept with probability
sqrt(t / f) + t / f, so "the" is mostly skipped and rare words always kept.
"""
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "http://mattmahoney.net/dc/text8.zip"
ANALOGY_URL = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"


def fetch(url, path):
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_words(max_tokens=None):
    with zipfile.ZipFile(fetch(URL, DATA / "text8.zip")) as z:
        words = z.read("text8").decode("ascii").split()
    return words[:max_tokens] if max_tokens else words


class Vocab:
    def __init__(self, words, min_count=5):
        counts = Counter(words)
        kept = [(w, c) for w, c in counts.most_common() if c >= min_count]
        self.words = [w for w, _ in kept]
        self.counts = np.array([c for _, c in kept], dtype=np.int64)
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self):
        return len(self.words)

    def encode(self, words):
        """Word list -> id array, dropping words outside the vocabulary."""
        idx = self.index
        return np.array([idx[w] for w in words if w in idx], dtype=np.int32)

    def keep_probability(self, t=1e-4):
        f = self.counts / self.counts.sum()
        return np.minimum(1.0, np.sqrt(t / f) + t / f)

    def subsample(self, ids, rng, t=1e-4):
        return ids[rng.random(len(ids)) < self.keep_probability(t)[ids]]


def load_corpus(max_tokens=None, min_count=5):
    words = load_words(max_tokens)
    vocab = Vocab(words, min_count)
    return vocab, vocab.encode(words)


def window_pairs(ids, window, rng):
    """(centre, context) pairs with word2vec's dynamic window.

    Each centre word draws a window size b from 1..window and pairs with the
    words up to b positions either side, so near neighbours count more often.
    """
    b = rng.integers(1, window + 1, len(ids))
    centres, contexts = [], []
    for k in range(1, window + 1):
        ok = b[:-k] >= k                     # centre i looks right to i + k
        centres.append(ids[:-k][ok])
        contexts.append(ids[k:][ok])
        ok = b[k:] >= k                      # centre i looks left to i - k
        centres.append(ids[k:][ok])
        contexts.append(ids[:-k][ok])
    return np.concatenate(centres), np.concatenate(contexts)


def load_analogies():
    """Google's 19,544 analogy questions as {section: [(a, b, c, d), ...]}, lowercased."""
    sections, current = {}, None
    for line in fetch(ANALOGY_URL, DATA / "questions-words.txt").read_text().splitlines():
        if line.startswith(":"):
            current = line[1:].strip()
            sections[current] = []
        elif line.strip():
            sections[current].append(tuple(line.lower().split()))
    return sections
