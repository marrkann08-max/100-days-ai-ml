"""word2vec against counting, and what the context window changes.

1. Data size: skip-gram (SGNS) and PPMI + SVD, both 100-dimensional with a
   5-word window, on the first 3 million words of text8 and on all 17 million.
   (The full-corpus SGNS numbers come from train.py.)
2. Window: PPMI + SVD on the full corpus with windows of 2, 5 and 10 words.

Scored on Google's analogy questions (3CosAdd, 30,000 most frequent words).
Writes results/compare.md and results/compare.json. About 15 minutes.
"""
import json
from pathlib import Path

import torch

from wordatlas.corpus import load_analogies, load_corpus
from wordatlas.ppmi import ppmi_vectors
from wordatlas.sgns import train
from wordatlas.vectors import Vectors, analogy_accuracy, summarise

ROOT = Path(__file__).parent
SMALL = 3_000_000


def score(words, matrix, sections):
    return summarise(analogy_accuracy(Vectors(words, matrix), sections))


def main():
    torch.set_num_threads(4)
    sections = load_analogies()
    full = json.loads((ROOT / "results" / "sgns.json").read_text())
    rows = {}
    vocab, ids = load_corpus(SMALL)
    rows["SGNS, 3M words"] = score(vocab.words, train(vocab, ids, epochs=full["args"]["epochs"], log=None), sections)
    print(rows, flush=True)
    rows["PPMI + SVD, 3M words"] = score(vocab.words[:30000], ppmi_vectors(ids)[0], sections)
    print(rows, flush=True)
    rows["SGNS, 17M words"] = full["summary"]
    vocab, ids = load_corpus()
    windows = {}
    for w in (2, 5, 10):
        matrix = ppmi_vectors(ids, window=w)[0]
        windows[w] = score(vocab.words[:30000], matrix, sections)
        if w == 5:
            Vectors(vocab.words[:30000], matrix).save(ROOT / "models" / "ppmi.npz")    # Tab in the app
        print("window", w, windows[w], flush=True)
    rows["PPMI + SVD, 17M words"] = windows[5]
    (ROOT / "results" / "compare.json").write_text(json.dumps({"size": rows, "window": windows}, indent=1))

    def pct(x):
        return f"{100 * x:.1f}%"

    lines = ["# word2vec vs. counting", "",
             "Accuracy on Google's analogy questions (3CosAdd over the 30,000 most frequent words; "
             f"questions with a rarer word are skipped, coverage {pct(rows['SGNS, 17M words']['coverage'])}). "
             "All models 100-dimensional.", "",
             "## Data size (5-word window)", "", "| Model | Semantic | Syntactic | Overall |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {k} | {pct(v['semantic'])} | {pct(v['syntactic'])} | {pct(v['overall'])} |" for k, v in rows.items()]
    lines += ["", "## Context window (PPMI + SVD, 17M words)", "", "| Window | Semantic | Syntactic | Overall |",
              "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {w} | {pct(v['semantic'])} | {pct(v['syntactic'])} | {pct(v['overall'])} |" for w, v in windows.items()]
    (ROOT / "results" / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
