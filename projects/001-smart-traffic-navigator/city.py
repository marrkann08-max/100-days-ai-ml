"""Bigger cities to test the routing on: a grid of blocks with fast avenues.

Every 4th row and column is an avenue (50 km/h); the rest are side streets
(25 km/h). A share of street segments is closed for construction. Blocks are
200 m, so a street segment takes 0.48 min and an avenue segment 0.24 min.
"""
import random

BLOCK_M = 200
STREET_KMH, AVENUE_KMH = 25, 50


def minutes(metres, kmh):
    return metres / (kmh * 1000 / 60)


def grid_city(n=30, closed=0.08, avenue_every=4, seed=0):
    """(travel_times, coords) for an n x n grid.

    Closures can cut off a corner of a block entirely, so afterwards closed
    segments are reopened, one at a time, until every intersection can be
    reached again (like a detour sign that leaves one lane open).
    """
    rng = random.Random(seed)
    coords = {(i, j): (i * BLOCK_M, j * BLOCK_M) for i in range(n) for j in range(n)}
    roads, closures = {}, []
    for i, j in coords:
        for di, dj in ((1, 0), (0, 1)):
            a, b = (i, j), (i + di, j + dj)
            if b not in coords:
                continue
            on_avenue = (j % avenue_every == 0) if di else (i % avenue_every == 0)
            time = minutes(BLOCK_M, AVENUE_KMH if on_avenue else STREET_KMH)
            if not on_avenue and rng.random() < closed:
                closures.append(((a, b), time))
                continue
            roads[a, b] = time
    _reconnect(roads, closures, coords)
    return roads, coords


def _reachable(roads, start):
    neighbours = {}
    for a, b in roads:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    seen, stack = {start}, [start]
    while stack:
        for nxt in neighbours.get(stack.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _reconnect(roads, closures, coords):
    seen = _reachable(roads, next(iter(coords)))
    while len(seen) < len(coords):
        for k, ((a, b), time) in enumerate(closures):
            if (a in seen) != (b in seen):
                roads[a, b] = time
                del closures[k]
                break
        seen = _reachable(roads, next(iter(coords)))


def corner_to_corner(n):
    return (0, 0), (n - 1, n - 1)
