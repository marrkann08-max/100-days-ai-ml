"""Can abundance fix greed? A sweep over how much food the platform carries.

With no solidarity, greed evolves (see README). Here the daily feast is raised
from 1.1x everyone's ration up to 3x, evolution runs for 120 generations, and
the last 10 generations are averaged. Two seeds each. Writes results/abundance.md.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np

from descent.evolution import Run
from descent.tower import Config

SURPLUS = [1.1, 1.5, 2.0, 3.0]
SEEDS = [0, 1]
GENERATIONS = 120


def main():
    rows = []
    for surplus in SURPLUS:
        config = replace(Config(), surplus=surplus)
        last = []
        for seed in SEEDS:
            run = Run(seed=seed, config=config, solidarity=0.0)
            for _ in range(GENERATIONS):
                run.run_generation()
            last += run.history[-10:]
        survival = np.mean([h["survival"] for h in last])
        top = np.mean([h["greed_top"] for h in last])
        bottom = np.mean([h["greed_bottom"] for h in last])
        rows.append((surplus, survival, top, bottom))
        print(rows[-1], flush=True)
    lines = ["# Can abundance fix greed?", "",
             f"No solidarity, {GENERATIONS} generations, last 10 averaged over seeds {SEEDS}. "
             "Portions are in rations; the maximum anyone can take is 3.", "",
             "| Food per day | Survival | Portion at the top | Portion at the bottom |",
             "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {s}x | {v:.0%} | {t:.2f} | {b:.2f} |" for s, v, t, b in rows]
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "abundance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
