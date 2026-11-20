"""Which of the evolved rules actually matter? Knock them out one at a time.

Starts from results/evolved.json and sets one urge to zero (or the view radius
back to the textbook 70), then measures survival on the same 10 fresh hunts as
benchmark.py. Writes results/ablation.md.
"""
import json
from pathlib import Path

import numpy as np

from murmur.flock import GENES, survival

ROOT = Path(__file__).parent
FRESH = tuple(range(500, 510))


def main():
    g = json.loads((ROOT / "results" / "evolved.json").read_text())
    evolved = np.array([g[k] for k in GENES])
    base = survival(evolved, seeds=FRESH)
    rows = [("nothing (evolved as is)", base)]
    for i, name in enumerate(GENES):
        knocked = evolved.copy()
        knocked[i] = 70.0 if name == "view" else 0.0
        label = "view radius back to 70" if name == "view" else f"no {name}"
        rows.append((label, survival(knocked, seeds=FRESH)))
        print(f"{label:<26} {rows[-1][1]:.3f}", flush=True)
    lines = ["# Ablation of the evolved flock", "",
             f"Survival after 800 steps, 80 birds, {len(FRESH)} hunts never used in evolution.", "",
             "| Knocked out | Survival | Change |", "| --- | ---: | ---: |"]
    lines += [f"| {n} | {s:.1%} | {(s - base) * 100:+.1f} pts |" for n, s in rows]
    (ROOT / "results" / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
