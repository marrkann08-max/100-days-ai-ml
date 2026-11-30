"""Train word2vec (skip-gram, negative sampling) on all of text8 and score it on Google's analogies.

Writes models/sgns.npz (the 30,000 most frequent words, float16, used by the
app) and results/sgns.json. About 20 minutes on a laptop CPU.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from wordatlas.corpus import load_analogies, load_corpus
from wordatlas.sgns import train
from wordatlas.vectors import Vectors, analogy_accuracy, summarise

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=None, help="use only the first N words (default: all 17M)")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for d in ("models", "results"):
        (ROOT / d).mkdir(exist_ok=True)
    vocab, ids = load_corpus(args.tokens)
    print(f"{len(ids):,} tokens, {len(vocab):,} words in the vocabulary", flush=True)
    t0 = time.time()
    matrix = train(vocab, ids, dim=args.dim, window=args.window, epochs=args.epochs,
                   log=lambda s: print(s, flush=True))
    seconds = time.time() - t0
    vectors = Vectors(vocab.words, matrix)
    vectors.save(ROOT / "models" / "sgns.npz", n=30000)
    acc = analogy_accuracy(vectors, load_analogies())
    out = {"args": vars(args), "seconds": round(seconds), "tokens": int(len(ids)), "vocab": len(vocab),
           "summary": summarise(acc), "sections": acc}
    (ROOT / "results" / "sgns.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]), flush=True)


if __name__ == "__main__":
    main()
