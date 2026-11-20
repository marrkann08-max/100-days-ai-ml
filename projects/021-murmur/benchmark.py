"""Evolve flock rules against the hawk, then compare with hand-made rules on fresh hunts.

Writes results/evolved.json (used by the app), results/benchmark.md and results/evolution.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from murmur.flock import CLASSIC, GENES, LONERS, evolve, survival

ROOT = Path(__file__).parent
FRESH = tuple(range(500, 510))
HAND_TUNED = np.array([1.0, 1.0, 1.5, 5.0, 0.2, 90.0])


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    best, history = evolve(generations=10, population=12, seed=0,
                           log=lambda g, b, m, x: print(f"gen {g}: best {b:.3f} mean {m:.3f}", flush=True))
    (ROOT / "results" / "evolved.json").write_text(json.dumps(dict(zip(GENES, map(float, best))), indent=2))
    rows = [("every bird for itself (no flocking, flees)", LONERS), ("classic boids (ignores the hawk)", CLASSIC),
            ("classic boids + flee, hand-tuned", HAND_TUNED), ("evolved", best)]
    lines = [f"Birds still alive after 800 steps, 80 birds, averaged over {len(FRESH)} hunts never used in evolution.", "",
             "| Rules | Survival | " + " | ".join(GENES) + " |", "| --- | --- |" + " --- |" * len(GENES)]
    for name, g in rows:
        s = survival(g, seeds=FRESH)
        lines.append(f"| {name} | {s:.0%} | " + " | ".join(f"{v:.2f}" if i < 5 else f"{v:.0f}" for i, v in enumerate(g)) + " |")
        print(name, round(s, 3))
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([h[1] for h in history], label="best", color="#e8a33c", lw=2)
    ax.plot([h[2] for h in history], label="population mean", color="#4a8fd8", lw=2)
    ax.set_xlabel("generation")
    ax.set_ylabel("survival")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "evolution.png", dpi=110)


if __name__ == "__main__":
    main()
