"""What happens when two creatures meet?

Two copies of the same creature are placed facing each other (the second one
rotated 180 degrees, so they glide towards each other) at a few sideways
offsets, then run for 500 steps. The outcome is classified by what is left:
  annihilate  - everything died
  merge       - one compact body
  survive     - two bodies (they bounced or passed)
  explode     - the world filled up
  mess        - anything else
A control runs each creature alone for the same time, so a creature that
dies or falls apart on its own isn't blamed on the collision.
Writes results/collisions.md and results/collision.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from lenia.app import load_creatures
from lenia.colours import colourise
from lenia.world import World

ROOT = Path(__file__).parent
SIZE, STEPS = 160, 500
OFFSETS = [0, 4, 8, 12]


def heading(rule, patch):
    """Direction the creature glides in, measured from a short solo run."""
    w = World(rule, 96)
    w.place(patch)
    w.step(40)
    a = w.centre()
    w.step(60)
    b = w.centre()
    d = (b - a + 48) % 96 - 48
    return d / max(np.linalg.norm(d), 1e-9)


def outcome(w):
    if w.mass() < 5:
        return "annihilate"
    if (w.a > 0.1).mean() > 0.06:
        return "explode"
    labels, n = ndimage.label(w.a > 0.1)
    sizes = np.bincount(labels.ravel())[1:]
    bodies = int((sizes > 20).sum())
    return {1: "merge", 2: "survive"}.get(bodies, "mess")


def alone(rule, patch):
    w = World(rule, SIZE)
    w.place(patch)
    w.step(STEPS)
    if w.mass() < 5:
        return "dies anyway"
    return "explodes anyway" if (w.a > 0.1).mean() > 0.06 else "lives"


def main():
    rows, shots = [], []
    for name, rule, patch in load_creatures():
        d = heading(rule, patch)
        results = [alone(rule, patch)]
        for off in OFFSETS:
            w = World(rule, SIZE)
            side = np.array([-d[1], d[0]]) * off
            c = SIZE / 2
            a = (np.array([c, c]) - d * 30).astype(int)
            b = (np.array([c, c]) + d * 30 + side).astype(int)
            w.place(patch, *a)
            w.place(np.rot90(patch, 2), *b)
            w.step(STEPS)
            results.append(outcome(w))
            if off == 0:
                shots.append((name, w.a.copy(), results[-1]))
        rows.append((name, results))
        print(name, results, flush=True)
    lines = ["# Collisions", "", f"Two copies meeting head-on on a {SIZE} x {SIZE} world, {STEPS} steps, "
             "at different sideways offsets (cells).", "",
             "| Creature | Alone (control) | " + " | ".join(f"offset {o}" for o in OFFSETS) + " |",
             "| --- | --- |" + " --- |" * len(OFFSETS)]
    lines += [f"| {n} | " + " | ".join(r) + " |" for n, r in rows]
    (ROOT / "results" / "collisions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, len(shots), figsize=(2.6 * len(shots), 2.9), facecolor="#101218")
    for ax, (name, a, result) in zip(axes, shots):
        ax.imshow(colourise(a))
        ax.set_title(f"{name}: {result}", color="#e6e9f0", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "collision.png", dpi=100, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
