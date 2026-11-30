"""Using word vectors: nearest neighbours, analogies, and the standard analogy benchmark.

Analogies use 3CosAdd (Mikolov et al., 2013): for "a is to b as c is to ?",
the answer is the word closest (by cosine) to b - a + c, excluding a, b and c.
The benchmark follows word2vec's compute-accuracy tool: only the 30,000 most
frequent words are searched, and questions with a word outside them are skipped
(coverage is reported).
"""
import numpy as np


class Vectors:
    def __init__(self, words, matrix):
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        m = np.asarray(matrix, dtype=np.float32)
        self.unit = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)

    def __contains__(self, w):
        return w in self.index

    def top(self, n):
        return Vectors(self.words[:n], self.unit[:n])

    def nearest(self, word_or_vec, n=10, exclude=()):
        v = self.unit[self.index[word_or_vec]] if isinstance(word_or_vec, str) else word_or_vec
        scores = self.unit @ (v / max(np.linalg.norm(v), 1e-8))
        skip = set(exclude) | ({word_or_vec} if isinstance(word_or_vec, str) else set())
        out = []
        for i in np.argsort(-scores):
            if self.words[i] not in skip:
                out.append((self.words[i], float(scores[i])))
                if len(out) == n:
                    break
        return out

    def analogy(self, a, b, c, n=5):
        """a is to b as c is to ?"""
        v = self.unit[self.index[b]] - self.unit[self.index[a]] + self.unit[self.index[c]]
        return self.nearest(v, n, exclude=(a, b, c))

    def similarity(self, a, b):
        return float(self.unit[self.index[a]] @ self.unit[self.index[b]])

    def save(self, path, n=None):
        n = n or len(self.words)
        np.savez_compressed(path, words=np.array(self.words[:n]), vectors=self.unit[:n].astype(np.float16))

    @staticmethod
    def load(path):
        d = np.load(path)
        return Vectors(d["words"].tolist(), d["vectors"].astype(np.float32))


SEMANTIC = ("capital-common-countries", "capital-world", "currency", "city-in-state", "family")


def analogy_accuracy(vectors, sections, restrict=30000, batch=2000):
    """Accuracy per section on the questions whose four words are all in the top `restrict` words."""
    v = vectors.top(restrict)
    out = {}
    for name, qs in sections.items():
        qs = [q for q in qs if all(w in v.index for w in q)]
        if not qs:
            out[name] = {"correct": 0, "asked": 0, "total": len(sections[name])}
            continue
        ids = np.array([[v.index[w] for w in q] for q in qs])
        correct = 0
        for s in range(0, len(ids), batch):
            q = ids[s:s + batch]
            target = v.unit[q[:, 1]] - v.unit[q[:, 0]] + v.unit[q[:, 2]]
            scores = target @ v.unit.T
            rows = np.arange(len(q))[:, None]
            scores[rows, q[:, :3]] = -np.inf                     # never answer with a question word
            correct += int((scores.argmax(1) == q[:, 3]).sum())
        out[name] = {"correct": correct, "asked": len(qs), "total": len(sections[name])}
    return out


def summarise(acc):
    """Semantic, syntactic and overall accuracy over the questions that were asked."""
    def pool(names):
        c = sum(acc[n]["correct"] for n in names)
        a = sum(acc[n]["asked"] for n in names)
        return c / a if a else 0.0
    sem = [n for n in acc if n in SEMANTIC]
    syn = [n for n in acc if n not in SEMANTIC]
    asked = sum(acc[n]["asked"] for n in acc)
    total = sum(acc[n]["total"] for n in acc)
    return {"semantic": pool(sem), "syntactic": pool(syn), "overall": pool(list(acc)), "coverage": asked / total}
