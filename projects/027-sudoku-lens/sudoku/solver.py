"""Sudoku: generate puzzles and solve them with constraint propagation + backtracking.

The solver keeps, for every empty cell, the set of digits still allowed. It
always fills the cell with the fewest options next (a 'naked single' first if
there is one), and backtracks when a cell runs out of options.
"""
import numpy as np


def candidates(grid, r, c):
    used = set(grid[r]) | set(grid[:, c]) | set(grid[r // 3 * 3:r // 3 * 3 + 3, c // 3 * 3:c // 3 * 3 + 3].ravel())
    return [d for d in range(1, 10) if d not in used]


def valid(grid):
    """True if no digit repeats in any row, column or box (zeros = empty are ignored)."""
    groups = [grid[i] for i in range(9)] + [grid[:, i] for i in range(9)] + \
             [grid[r:r + 3, c:c + 3].ravel() for r in (0, 3, 6) for c in (0, 3, 6)]
    for g in groups:
        g = g[g > 0]
        if len(g) != len(set(g)):
            return False
    return True


def solve(grid, limit=2, stats=None):
    """Returns (solution or None, number of solutions found up to `limit`).

    Pass a dict as `stats` to see how hard it worked: `guesses` counts cells
    where it had to try more than one digit, `dead_ends` counts backtracks.
    """
    grid = np.array(grid, int)
    if stats is None:
        stats = {}
    stats.update(guesses=0, dead_ends=0, nodes=0)
    if not valid(grid):
        return None, 0
    found = []

    def search(g):
        stats["nodes"] += 1
        empty = [(r, c) for r in range(9) for c in range(9) if g[r, c] == 0]
        if not empty:
            found.append(g.copy())
            return len(found) >= limit
        best, opts = None, None
        for r, c in empty:
            o = candidates(g, r, c)
            if not o:
                stats["dead_ends"] += 1
                return False
            if opts is None or len(o) < len(opts):
                best, opts = (r, c), o
                if len(o) == 1:
                    break
        r, c = best
        if len(opts) > 1:
            stats["guesses"] += 1
        for d in opts:
            g[r, c] = d
            if search(g):
                return True
        g[r, c] = 0
        return False

    search(grid)
    return (found[0] if found else None), len(found)


def generate(seed, clues=30):
    """A random full grid, then remove digits while the puzzle keeps exactly one solution."""
    rng = np.random.default_rng(seed)
    base = np.array([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)])
    digits = rng.permutation(9) + 1
    full = digits[base - 1]
    bands = rng.permutation(3)
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in bands])
    stacks = rng.permutation(3)
    cols = np.concatenate([s * 3 + rng.permutation(3) for s in stacks])
    full = full[rows][:, cols]
    puzzle = full.copy()
    for r, c in rng.permutation([(r, c) for r in range(9) for c in range(9)]):
        if (puzzle > 0).sum() <= clues:
            break
        keep = puzzle[r, c]
        puzzle[r, c] = 0
        if solve(puzzle)[1] != 1:
            puzzle[r, c] = keep
    return puzzle, full
