"""Does the evolved flock still win against a faster hawk?

Evolution only ever saw a hawk at 1.5x bird speed. This races the hand-tuned
and evolved flocks against hawks from 1.25x to 2.25x bird speed on the same 10
fresh hunts. Writes results/hawk_speed.md.
"""
import json
from pathlib import Path

import numpy as np

from murmur.flock import GENES, World

ROOT = Path(__file__).parent
FRESH = range(500, 510)
HAWK = [5.0, 6.0, 7.0, 8.0, 9.0]          # birds fly at 4.0
HAND_TUNED = np.array([1.0, 1.0, 1.5, 5.0, 0.2, 90.0])


def survival(genome, hawk_speed):
    out = []
    for s in FRESH:
        w = World(genome, birds=80, seed=s, hawk_speed=hawk_speed)
        for _ in range(800):
            w.step()
        out.append(w.alive.mean())
    return float(np.mean(out))


def main():
    g = json.loads((ROOT / "results" / "evolved.json").read_text())
    evolved = np.array([g[k] for k in GENES])
    rows = []
    for h in HAWK:
        rows.append((h, survival(HAND_TUNED, h), survival(evolved, h)))
        print(rows[-1], flush=True)
    lines = ["# Faster hawks", "", "Survival after 800 steps, 80 birds flying at 4.0, 10 hunts never used in evolution. "
             "Evolution used a hawk at 6.0.", "",
             "| Hawk speed | vs. birds | Hand-tuned + flee | Evolved | Evolved advantage |", "| ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {h:.0f} | {h / 4:.2f}x | {a:.1%} | {b:.1%} | {(b - a) * 100:+.1f} pts |" for h, a, b in rows]
    (ROOT / "results" / "hawk_speed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
