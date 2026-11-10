"""Find the chemistry that grows a target texture.

The search is a cross-entropy method (a simple evolution strategy):
  1. sample a population of (feed, kill) recipes from a Gaussian,
  2. grow each one and measure how far its texture is from the target,
  3. refit the Gaussian to the best quarter and repeat.

Real photos have an unknown scale and an unknown polarity (dark spots on light,
or the reverse), so the target is compared at three zoom levels and both
polarities, and the closest match counts.
"""
import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chemistry import grow_many
from .texture import distance, fingerprint

LOW = np.array([0.010, 0.045])     # feed, kill bounds
HIGH = np.array([0.100, 0.070])


@dataclass
class Result:
    feed: float
    kill: float
    score: float
    field: np.ndarray
    history: list = field(default_factory=list)   # (generation, best, mean) per generation
    seconds: float = 0.0


def _resize(img, size):
    from PIL import Image
    a = np.asarray(img, float)
    lo, hi = a.min(), a.max()
    scaled = (a - lo) / (hi - lo + 1e-9) * 255
    out = Image.fromarray(scaled.astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return np.asarray(out, float) / 255


def target_fingerprints(img, size=96):
    """Fingerprints of the target at three zoom levels and both polarities."""
    img = np.asarray(img, float)
    out = []
    h, w = img.shape
    side = min(h, w)
    for zoom in (1.0, 0.7, 0.5):
        crop = int(side * zoom)
        y0, x0 = (h - crop) // 2, (w - crop) // 2
        patch = _resize(img[y0:y0 + crop, x0:x0 + crop], size)
        out.append(fingerprint(patch))
        out.append(fingerprint(1 - patch))
    return out


def score(v, targets):
    fp = fingerprint(v)
    return min(distance(fp, t) for t in targets)


def find_recipe(target_img, generations=10, population=16, size=96, steps=3000, seed=0, log=print):
    started = time.time()
    targets = target_fingerprints(target_img, size)
    rng = np.random.default_rng(seed)
    mean = (LOW + HIGH) / 2
    std = (HIGH - LOW) / 3
    best = None
    history = []
    for gen in range(generations):
        pop = np.clip(mean + std * rng.standard_normal((population, 2)), LOW, HIGH)
        fields = grow_many(pop[:, 0], pop[:, 1], size=size, steps=steps, seed=seed + 1)
        scores = np.array([score(v, targets) for v in fields])
        order = np.argsort(scores)
        if best is None or scores[order[0]] < best.score:
            best = Result(float(pop[order[0], 0]), float(pop[order[0], 1]), float(scores[order[0]]), fields[order[0]])
        elite = pop[order[: population // 4]]
        mean = elite.mean(axis=0)
        std = np.maximum(elite.std(axis=0), (HIGH - LOW) * 0.01)
        history.append((gen, float(scores[order[0]]), float(scores.mean())))
        log(f"gen {gen:2d}  best {scores[order[0]]:.4f}  mean {scores.mean():.4f}  "
            f"feed {mean[0]:.4f} kill {mean[1]:.4f}")
    best.history = history
    best.seconds = time.time() - started
    return best


def load_image(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), float) / 255


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find the reaction-diffusion recipe for a texture photo.")
    ap.add_argument("image", type=Path)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("match.png"))
    args = ap.parse_args(argv)
    from PIL import Image
    from .chemistry import colourise
    res = find_recipe(load_image(args.image), generations=args.generations)
    print(f"\nbest recipe: feed {res.feed:.4f}  kill {res.kill:.4f}  (score {res.score:.4f}, {res.seconds:.0f}s)")
    Image.fromarray(colourise(res.field, "ink")).resize((384, 384), Image.NEAREST).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
