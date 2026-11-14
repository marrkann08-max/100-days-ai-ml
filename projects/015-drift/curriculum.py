"""How many training tracks does a driver need?

benchmark.py compares 1 and 3 training tracks. This sweeps 1, 2, 3 and 5,
with the same 25 generations of 60 cars, and races each champion on the same
20 unseen tracks. Writes results/training_tracks.md.
"""
from pathlib import Path

import numpy as np

from drift.evolve import Evolution, Race
from drift.track import Track, random_track

ROOT = Path(__file__).parent
COUNTS = [1, 2, 3, 5]
UNSEEN = range(100, 120)
GENERATIONS = 25


def evaluate(champion, unseen):
    return np.array([Race(t, champion[None]).run()[0] for t in unseen])


def main():
    unseen = [Track(random_track(s)) for s in UNSEEN]
    rows = []
    for k in COUNTS:
        evo = Evolution(seed=0)
        evo.train([Track(random_track(s)) for s in range(k)], GENERATIONS)
        laps = evaluate(evo.champion, unseen)
        rows.append((k, np.mean(laps >= 2), np.median(np.minimum(laps, 2)), k * GENERATIONS))
        print(rows[-1], flush=True)
    lines = ["# How many training tracks?", "",
             f"{GENERATIONS} generations of 60 cars on k random tracks, champion raced on {len(unseen)} unseen tracks.", "",
             "| Training tracks | Unseen tracks finished | Median laps (of 2) | Races run while training |",
             "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {k} | {f:.0%} | {m:.2f} | {r} |" for k, f, m, r in rows]
    (ROOT / "results" / "training_tracks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
