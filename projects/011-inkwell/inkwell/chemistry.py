"""Gray-Scott reaction-diffusion on a wrapping grid.

Two chemicals, U and V, spread out at different speeds. V eats U to make more
of itself (U + 2V -> 3V). U is fed in from outside at rate F and V decays at
rate F + k. Those two numbers, F and k, decide whether you get spots, stripes,
coral, or cells that keep splitting.
"""
from dataclasses import dataclass

import numpy as np

DU, DV = 0.16, 0.08   # diffusion rates: U spreads twice as fast as V


@dataclass(frozen=True)
class Recipe:
    name: str
    feed: float
    kill: float
    note: str


RECIPES = [
    Recipe("coral", 0.0545, 0.062, "branching growth that fills the dish"),
    Recipe("mitosis", 0.0367, 0.0649, "spots that grow and split in two"),
    Recipe("maze", 0.029, 0.057, "winding stripes like a fingertip"),
    Recipe("holes", 0.039, 0.058, "a sheet of ink full of round holes"),
    Recipe("spots", 0.030, 0.0625, "a tight grid of leopard-like spots"),
    Recipe("worms", 0.046, 0.063, "short worms that curl and loop"),
]


def laplacian(a):
    """How much each cell differs from its neighbours (5-point stencil, wrapping edges)."""
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)


class Dish:
    def __init__(self, size=256, recipe=RECIPES[0], seed=0):
        self.size = size
        self.recipe = recipe
        self.u = np.ones((size, size))
        self.v = np.zeros((size, size))
        self.rng = np.random.default_rng(seed)

    def drop(self, x, y, radius=6):
        """Add a blob of V (the 'ink') centred on cell (x, y)."""
        yy, xx = np.ogrid[:self.size, :self.size]
        dx = (xx - x + self.size / 2) % self.size - self.size / 2   # wrap-aware distance
        dy = (yy - y + self.size / 2) % self.size - self.size / 2
        mask = dx * dx + dy * dy <= radius * radius
        self.u[mask] = 0.5
        self.v[mask] = 0.25 + 0.02 * self.rng.random(mask.sum())

    def erase(self, x, y, radius=10):
        yy, xx = np.ogrid[:self.size, :self.size]
        dx = (xx - x + self.size / 2) % self.size - self.size / 2
        dy = (yy - y + self.size / 2) % self.size - self.size / 2
        mask = dx * dx + dy * dy <= radius * radius
        self.u[mask], self.v[mask] = 1.0, 0.0

    def step(self, n=1, dt=1.0):
        f, k = self.recipe.feed, self.recipe.kill
        u, v = self.u, self.v
        for _ in range(n):
            uvv = u * v * v
            u += dt * (DU * laplacian(u) - uvv + f * (1 - u))
            v += dt * (DV * laplacian(v) + uvv - (f + k) * v)
        np.clip(u, 0, 1, out=u)
        np.clip(v, 0, 1, out=v)

    def clear(self):
        self.u[:] = 1.0
        self.v[:] = 0.0


def grow_many(feeds, kills, size=96, steps=3000, seed=0, drops=14):
    """Grow one dish per (feed, kill) pair at once, all from the same random drops.

    Arrays have shape (n, size, size), so a whole population of recipes runs in
    a single set of NumPy operations. Returns the final V fields.
    """
    feeds = np.asarray(feeds, float)[:, None, None]
    kills = np.asarray(kills, float)[:, None, None]
    n = len(feeds)
    single = Dish(size, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(drops):
        single.drop(*rng.integers(0, size, 2), radius=int(rng.integers(3, 7)))
    u = np.repeat(single.u[None], n, axis=0)
    v = np.repeat(single.v[None], n, axis=0)

    def lap(a):
        return (np.roll(a, 1, 1) + np.roll(a, -1, 1) + np.roll(a, 1, 2) + np.roll(a, -1, 2) - 4 * a)

    for _ in range(steps):
        uvv = u * v * v
        u += DU * lap(u) - uvv + feeds * (1 - u)
        v += DV * lap(v) + uvv - (feeds + kills) * v
    return np.clip(v, 0, 1)


def blobs(v, threshold=0.2):
    """Count separate patches of ink. Neighbours are up/down/left/right, and the edges wrap,
    so a spot cut in half by the border still counts once. Returns (count, share of cells inked)."""
    ink = np.asarray(v) > threshold
    h, w = ink.shape
    label = np.full(ink.shape, -1, dtype=int)
    count = 0
    for y0, x0 in zip(*np.nonzero(ink)):
        if label[y0, x0] >= 0:
            continue
        stack = [(y0, x0)]
        label[y0, x0] = count
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y - 1) % h, x), ((y + 1) % h, x), (y, (x - 1) % w), (y, (x + 1) % w):
                if ink[ny, nx] and label[ny, nx] < 0:
                    label[ny, nx] = count
                    stack.append((ny, nx))
        count += 1
    return count, float(ink.mean())


# Ink palettes: V concentration (0..~0.5) mapped through a few colour stops.
PALETTES = {
    "ink": [(0.0, (245, 240, 228)), (0.15, (200, 190, 175)), (0.3, (40, 50, 90)), (0.5, (10, 12, 30))],
    "ember": [(0.0, (8, 6, 12)), (0.15, (120, 20, 30)), (0.3, (240, 120, 40)), (0.5, (255, 240, 190))],
    "reef": [(0.0, (6, 20, 40)), (0.15, (20, 110, 140)), (0.3, (120, 230, 200)), (0.5, (250, 255, 240))],
}


def colourise(v, palette="ink"):
    stops = PALETTES[palette]
    xs = [s[0] for s in stops]
    out = np.empty(v.shape + (3,), dtype=np.uint8)
    for c in range(3):
        out[..., c] = np.interp(v, xs, [s[1][c] for s in stops])
    return out
