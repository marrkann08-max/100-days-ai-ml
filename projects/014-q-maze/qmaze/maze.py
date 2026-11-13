"""Mazes on a grid of cells. 0 = floor, 1 = wall, 2 = lava (big penalty, episode ends)."""
from collections import deque

import numpy as np

FLOOR, WALL, LAVA = 0, 1, 2
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]        # up, right, down, left
ARROWS = "↑→↓←"


def generate(rows=15, cols=21, loops=0.08, lava=6, seed=0):
    """A random maze from a depth-first carve, plus a few extra openings (loops) so
    there's more than one way through, and some lava cells on side paths."""
    rows, cols = rows | 1, cols | 1                # odd sizes keep walls between cells
    rng = np.random.default_rng(seed)
    grid = np.ones((rows, cols), dtype=np.int8)
    stack = [(1, 1)]
    grid[1, 1] = FLOOR
    while stack:
        r, c = stack[-1]
        options = [(r + 2 * dr, c + 2 * dc, dr, dc) for dr, dc in MOVES
                   if 0 < r + 2 * dr < rows - 1 and 0 < c + 2 * dc < cols - 1 and grid[r + 2 * dr, c + 2 * dc] == WALL]
        if not options:
            stack.pop()
            continue
        nr, nc, dr, dc = options[rng.integers(len(options))]
        grid[r + dr, c + dc] = FLOOR
        grid[nr, nc] = FLOOR
        stack.append((nr, nc))
    inner = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1) if grid[r, c] == WALL
             and ((grid[r - 1, c] == FLOOR and grid[r + 1, c] == FLOOR) or (grid[r, c - 1] == FLOOR and grid[r, c + 1] == FLOOR))]
    for i in rng.choice(len(inner), int(len(inner) * loops), replace=False):
        grid[inner[i]] = FLOOR
    start, goal = (1, 1), (rows - 2, cols - 2)
    best = shortest_path(grid, start, goal)
    on_path = set(best)
    floor = [(r, c) for r, c in zip(*np.nonzero(grid == FLOOR)) if (r, c) not in on_path and (r, c) != start]
    placed = 0
    for i in rng.permutation(len(floor)):
        if placed == lava:
            break
        cell = floor[i]
        grid[cell] = LAVA
        if shortest_path(grid, start, goal) is None:   # never block the way through
            grid[cell] = FLOOR
            continue
        placed += 1
    return grid, start, goal


def shortest_path(grid, start, goal):
    """Breadth-first search over floor cells. Returns the list of cells, or None."""
    prev = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = prev[cell]
            return path[::-1]
        for dr, dc in MOVES:
            nxt = (cell[0] + dr, cell[1] + dc)
            if grid[nxt] == FLOOR and nxt not in prev:
                prev[nxt] = cell
                queue.append(nxt)
    return None
