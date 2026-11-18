"""Two checks without a camera.

1. Gesture reader: accuracy on simulated hands (random tilt, size, position,
   left/right, jitter) vs. how many examples per gesture it was shown.
2. Opponent: its win rate against simulated players with different habits.
Writes results/benchmark.md.
"""
from pathlib import Path

import numpy as np

from handduel.learn import BEATS, MOVES, GestureReader, Opponent, result
from handduel.synthetic import POSES, sample

ROOT = Path(__file__).parent


def reader_accuracy(per_class, rng, tests=100):
    reader = GestureReader()
    for pose in POSES:
        for _ in range(per_class):
            p, left = sample(pose, rng)
            reader.add(p, pose, left)
    ok = 0
    for pose in POSES:
        for _ in range(tests):
            p, left = sample(pose, rng)
            ok += reader.predict(p, left)[0] == pose
    return ok / (tests * len(POSES))


PLAYERS = {
    "truly random": lambda h, rng: MOVES[int(rng.integers(3))],
    "favours rock (50%)": lambda h, rng: "rock" if rng.random() < 0.5 else MOVES[int(rng.integers(3))],
    "cycles R -> P -> S": lambda h, rng: MOVES[(MOVES.index(h[-1][0]) + 1) % 3] if h else "rock",
    "repeats after a win": lambda h, rng: (h[-1][0] if h and result(*h[-1]) == "win" else MOVES[int(rng.integers(3))]),
    "plays what beat them": lambda h, rng: (BEATS[h[-1][0]] if h and result(*h[-1]) == "lose" else MOVES[int(rng.integers(3))]),
}


def duel(player, rounds, seed):
    rng = np.random.default_rng(seed)
    ai = Opponent(seed=seed)
    tally = {"win": 0, "lose": 0, "draw": 0}
    for _ in range(rounds):
        mine = ai.choose()
        human = player(ai.history, rng)
        ai.observe(human, mine)
        tally[result(human, mine)] += 1          # from the human's side
    return tally


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lines = ["## Gesture reader (6 gestures, simulated hands)", "", "| Examples per gesture | Accuracy |", "| --- | --- |"]
    for n in (1, 3, 10, 30):
        acc = np.mean([reader_accuracy(n, rng) for _ in range(3)])
        lines.append(f"| {n} | {acc:.0%} |")
        print(n, acc)
    lines += ["", "## Opponent (200 rounds, averaged over 50 matches)", "",
              "| Player's habit | AI wins | Player wins | Draws |", "| --- | --- | --- | --- |"]
    for name, player in PLAYERS.items():
        t = [duel(player, 200, s) for s in range(50)]
        ai_w = np.mean([x["lose"] for x in t]) / 200
        hu_w = np.mean([x["win"] for x in t]) / 200
        dr = np.mean([x["draw"] for x in t]) / 200
        lines.append(f"| {name} | {ai_w:.0%} | {hu_w:.0%} | {dr:.0%} |")
        print(name, round(ai_w, 2), round(hu_w, 2))
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
