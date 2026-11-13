"""Q-learning vs. SARSA on the same mazes.

Both explore with a fixed epsilon of 0.1 (no decay), so the difference between
them shows: Q-learning learns the best route as if it never slipped, SARSA
learns a route that is safe *given* it sometimes moves at random. Writes
results/q_vs_sarsa.md.
"""
from pathlib import Path

import numpy as np

from qmaze.agent import Agent
from qmaze.maze import LAVA, MOVES, generate, shortest_path

MAZES, EPISODES, EPS = 20, 1500, 0.1
ALPHAS = [0.1, 0.5]
WINDOW = 300


def lava_neighbours(grid, path):
    """Cells on the route that are next to lava (one random move from dying)."""
    return sum(any(grid[r + dr, c + dc] == LAVA for dr, dc in MOVES) for r, c in path)


def main():
    rows = {(m, al): [] for al in ALPHAS for m in ("q", "sarsa")}
    for seed in range(MAZES):
        grid, start, goal = generate(rows=11, cols=15, loops=0.25, lava=14, seed=seed)
        best = len(shortest_path(grid, start, goal)) - 1
        for method, alpha in rows:
            a = Agent(grid, start, goal, alpha=alpha, epsilon=EPS, epsilon_decay=1.0, epsilon_min=EPS, seed=seed,
                      method=method)
            a.run_episodes(EPISODES)
            path = a.greedy_path()
            reached = path[-1] == goal
            last = a.outcomes[-WINDOW:]
            rows[method, alpha].append((
                a.outcomes.count("lava") / EPISODES,
                (len(path) - 1) / best if reached else np.nan,
                lava_neighbours(grid, path) if reached else np.nan,
                np.mean([o == "goal" for o in last]),
                np.mean([o == "timeout" for o in last]),
            ))
    lines = ["# Q-learning vs. SARSA", "",
             f"{MAZES} random mazes (11 x 15, extra openings, 14 lava cells), {EPISODES} episodes each, "
             f"epsilon fixed at {EPS}.", "",
             f"| Method | Learning rate | Lava deaths (all episodes) | Greedy route vs. shortest | Route cells next to lava | Exit reached (last {WINDOW}) | Timed out (last {WINDOW}) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (method, alpha), r in rows.items():
        a = np.array(r, float)
        label = "Q-learning" if method == "q" else "SARSA"
        lines.append(f"| {label} | {alpha} | {np.nanmean(a[:, 0]):.1%} | {np.nanmean(a[:, 1]):.2f}x | "
                     f"{np.nanmean(a[:, 2]):.1f} | {np.nanmean(a[:, 3]):.1%} | {np.nanmean(a[:, 4]):.1%} |")
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "q_vs_sarsa.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
