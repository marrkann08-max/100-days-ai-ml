"""How hard does the solver have to think?

Puzzles from the generator at different clue counts, plus a famous "hardest"
puzzle published by Arto Inkala in 2012. For each: how many cells needed a
guess, how many dead ends it backed out of, and the time. Writes
results/difficulty.md.
"""
import time
from pathlib import Path

import numpy as np

from sudoku.solver import generate, solve

ROOT = Path(__file__).parent
CLUES = [45, 35, 30, 26, 24]
PER = 20
INKALA = """8........ ..36..... .7..9.2.. .5...7... ....457.. ...1...3. ..1....68 ..85...1. .9....4.."""


def parse(text):
    return np.array([[0 if ch == "." else int(ch) for ch in row] for row in text.split()])


def measure(puzzle):
    stats = {}
    t = time.perf_counter()
    sol, count = solve(puzzle, stats=stats)
    return stats, time.perf_counter() - t, count


def main():
    rows = []
    for clues in CLUES:
        results = []
        for i in range(PER):
            puzzle, _ = generate(5000 + 100 * clues + i, clues=clues)
            results.append((int((puzzle > 0).sum()), *measure(puzzle)))
        actual = np.mean([r[0] for r in results])
        guesses = np.mean([r[1]["guesses"] for r in results])
        dead = np.mean([r[1]["dead_ends"] for r in results])
        no_guess = np.mean([r[1]["guesses"] == 0 for r in results])
        ms = np.median([r[2] for r in results]) * 1000
        rows.append((f"generated, aim {clues} clues", f"{actual:.1f}", f"{no_guess:.0%}", f"{guesses:.1f}", f"{dead:.1f}", f"{ms:.0f} ms"))
        print(rows[-1], flush=True)
    stats, secs, count = measure(parse(INKALA))
    rows.append(("Inkala's 'hardest' (2012)", "21", "no", str(stats["guesses"]), str(stats["dead_ends"]), f"{secs * 1000:.0f} ms"))
    print(rows[-1], "solutions:", count)
    lines = ["# Solver difficulty", "", f"{PER} generated puzzles per row (median time). Guesses = cells with more than one "
             "candidate when it had to choose; dead ends = backtracks. Uniqueness is checked too, so it searches past "
             "the first solution.", "",
             "| Puzzles | Clues | Solved without guessing | Guesses | Dead ends | Time |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (ROOT / "results" / "difficulty.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
