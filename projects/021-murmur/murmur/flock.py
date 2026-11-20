"""Boids (Reynolds, 1987) with a hawk, vectorised in NumPy.

Each bird steers by a weighted sum of five urges, using only birds within its
view radius:
  cohesion    - towards the middle of its neighbours
  alignment   - match its neighbours' heading
  separation  - away from birds that are too close
  flee        - away from the hawk, if it can see it
  wander      - a little randomness
The hawk chases the nearest bird and catches it if it gets close enough. The
five weights (plus view radius) are the flock's "genome".
"""
from dataclasses import dataclass

import numpy as np

WORLD = 900.0
GENES = ["cohesion", "alignment", "separation", "flee", "wander", "view"]
LOW = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 30.0])
HIGH = np.array([3.0, 3.0, 6.0, 8.0, 1.0, 160.0])

CLASSIC = np.array([1.0, 1.0, 1.5, 0.0, 0.2, 70.0])     # textbook boids, ignores the hawk
LONERS = np.array([0.0, 0.0, 1.0, 2.0, 0.6, 70.0])       # no flocking, just run


@dataclass
class World:
    genome: np.ndarray
    birds: int = 120
    seed: int = 0
    bird_speed: float = 4.0
    hawk_speed: float = 6.0
    catch: float = 10.0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.pos = self.rng.uniform(0.3, 0.7, (self.birds, 2)) * WORLD
        ang = self.rng.uniform(0, 2 * np.pi, self.birds)
        self.vel = np.column_stack([np.cos(ang), np.sin(ang)]) * self.bird_speed
        self.alive = np.ones(self.birds, bool)
        self.hawk = np.array([0.05, 0.05]) * WORLD
        self.hawk_vel = np.zeros(2)
        self.hawk_cooldown = 0
        self.steps = 0
        self.caught = 0

    @staticmethod
    def wrap(d):
        return (d + WORLD / 2) % WORLD - WORLD / 2

    def step(self, hawk_target=None):
        c, a, s, f, w, view = self.genome
        idx = np.flatnonzero(self.alive)
        p, v = self.pos[idx], self.vel[idx]
        d = self.wrap(p[None, :, :] - p[:, None, :])                 # d[i, j] = j - i
        dist = np.linalg.norm(d, axis=-1)
        near = (dist < view) & (dist > 0)
        count = near.sum(1, keepdims=True)
        safe = np.maximum(count, 1)
        cohesion = (d * near[..., None]).sum(1) / safe
        alignment = (v[None] * near[..., None]).sum(1) / safe - v
        close = near & (dist < 18)
        separation = -(d / np.maximum(dist, 1e-6)[..., None] ** 2 * close[..., None]).sum(1) * 18
        to_hawk = self.wrap(self.hawk - p)
        hd = np.linalg.norm(to_hawk, axis=1, keepdims=True)
        flee = -to_hawk / np.maximum(hd, 1e-6) * (hd < view * 1.5)
        wander = self.rng.normal(0, 1, p.shape)
        steer = (c * norm(cohesion) + a * norm(alignment) + s * norm(separation) + f * flee + w * wander) * (count > 0) \
            + (f * flee + w * wander) * (count == 0)
        v = v + 0.25 * steer
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6) * self.bird_speed
        self.vel[idx] = v
        self.pos[idx] = (p + v) % WORLD

        if hawk_target is None:                                      # chase the nearest bird
            if len(idx) == 0:
                return
            gaps = np.linalg.norm(self.wrap(self.pos[idx] - self.hawk), axis=1)
            hawk_target = self.pos[idx[np.argmin(gaps)]]
        want = self.wrap(np.asarray(hawk_target) - self.hawk)
        if self.hawk_cooldown > 0:
            self.hawk_cooldown -= 1
            want = -want                                             # after a catch, the hawk circles off
        self.hawk_vel = 0.85 * self.hawk_vel + 0.15 * want / max(np.linalg.norm(want), 1e-6) * self.hawk_speed
        self.hawk = (self.hawk + self.hawk_vel) % WORLD
        gaps = np.linalg.norm(self.wrap(self.pos[idx] - self.hawk), axis=1)
        if self.hawk_cooldown == 0 and len(gaps) and gaps.min() < self.catch:
            self.alive[idx[np.argmin(gaps)]] = False
            self.caught += 1
            self.hawk_cooldown = 10
        self.steps += 1


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def survival(genome, seeds=(0, 1, 2), steps=800, birds=80):
    """Average fraction of birds still alive after `steps`, over a few starting positions."""
    out = []
    for s in seeds:
        world = World(np.asarray(genome, float), birds=birds, seed=s)
        for _ in range(steps):
            world.step()
        out.append(world.alive.mean())
    return float(np.mean(out))


def evolve(generations=12, population=16, seed=0, log=None):
    """A simple real-valued genetic algorithm over the six genes."""
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LOW, HIGH, (population, len(GENES)))
    pop[0] = CLASSIC
    history = []
    best, best_fit = None, -1.0
    for g in range(generations):
        seeds = tuple(int(x) for x in rng.integers(0, 10_000, 3))      # new hunts every generation
        fit = np.array([survival(x, seeds) for x in pop])
        order = np.argsort(-fit)
        if fit[order[0]] > best_fit:
            best, best_fit = pop[order[0]].copy(), float(fit[order[0]])
        history.append((g, float(fit[order[0]]), float(fit.mean())))
        if log:
            log(g, fit[order[0]], fit.mean(), pop[order[0]])
        parents = pop[order[: population // 4]]
        kids = [pop[order[0]].copy(), pop[order[1]].copy()]
        while len(kids) < population:
            a, b = parents[rng.integers(len(parents), size=2)]
            t = rng.random(len(GENES))
            child = a * t + b * (1 - t) + rng.normal(0, 0.1, len(GENES)) * (HIGH - LOW)
            kids.append(np.clip(child, LOW, HIGH))
        pop = np.array(kids)
    return best, history
