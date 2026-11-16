"""How fast should Thompson sampling forget?

Sweeps the per-visitor discount of the forgetting Thompson sampler, in a world
with fixed click rates and one where they drift, 100 simulated sites each.
Writes results/forgetting.md.
"""
from functools import partial
from pathlib import Path

import numpy as np

from bandit.strategies import Thompson, headlines, simulate

ROOT = Path(__file__).parent
DISCOUNTS = [0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0]
RUNS, STEPS = 100, 5000


def regret(discount, drift):
    cls = partial(Thompson, discount=discount)
    return np.mean([simulate(cls, headlines(np.random.default_rng(r), 6), STEPS, r, drift)[-1] for r in range(RUNS)])


def main():
    rows = [(d, regret(d, 0.0), regret(d, 0.004)) for d in DISCOUNTS]
    for d, f, v in rows:
        print(f"{d:<7} fixed {f:6.1f}  drifting {v:6.1f}", flush=True)
    lines = ["# How fast should Thompson sampling forget?", "",
             f"Clicks lost after {STEPS:,} visitors, average of {RUNS} sites with 6 headlines.", "",
             "| Discount per visitor | Memory (visitors) | Fixed rates | Drifting rates |", "| ---: | ---: | ---: | ---: |"]
    for d, f, v in rows:
        memory = "forever" if d == 1 else f"~{1 / (1 - d):,.0f}"
        lines.append(f"| {d} | {memory} | {f:.1f} | {v:.1f} |")
    (ROOT / "results" / "forgetting.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
