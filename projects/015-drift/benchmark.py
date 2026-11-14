"""Does a driver trained on one track drive on tracks it has never seen?

Trains two populations for 25 generations, one on a single track and one on
three, then races each champion on 20 unseen random tracks. Writes
results/generalisation.md and assets/preview.png.
"""
from pathlib import Path

import numpy as np

from drift.evolve import Evolution, Race
from drift.track import Track, random_track

ROOT = Path(__file__).parent
UNSEEN = range(100, 120)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    unseen = [Track(random_track(s)) for s in UNSEEN]
    rows = []
    for label, seeds in (("1 training track", [0]), ("3 training tracks", [0, 1, 2])):
        evo = Evolution(seed=0)
        evo.train([Track(random_track(s)) for s in seeds], 25)
        n = len(unseen[0].centre)
        laps = np.array([Race(t, evo.champion[None]).run()[0] for t in unseen])
        finished = np.mean(laps >= 2)
        rows.append((label, finished, np.median(np.minimum(laps, 2))))
        print(label, f"finished {finished:.0%}")
    lines = ["| Trained on | Unseen tracks finished (2 laps) | Median laps |", "| --- | --- | --- |"]
    lines += [f"| {l} | {f:.0%} | {m:.2f} |" for l, f, m in rows]
    (ROOT / "results" / "generalisation.md").write_text(
        f"Champion after 25 generations of 60 cars, raced on {len(unseen)} random tracks it never saw.\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
