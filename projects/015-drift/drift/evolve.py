"""Cars, their neural-network brains, and the genetic algorithm that breeds them.

Each car sees the track through 7 distance rays (from hard left to hard right)
plus its own speed. A small network (8 -> 10 -> 2, tanh) turns that into
steering and throttle. Nobody trains the network with examples: a population
of 60 random brains races, the ones that get furthest round the track have
children (copies with a bit of random noise), and the rest are replaced.
The whole population is simulated at once with NumPy arrays.
"""
from dataclasses import dataclass, field

import numpy as np

RAYS = np.radians([-75, -40, -15, 0, 15, 40, 75])
RAY_LEN = 160
N_IN, N_HID, N_OUT = len(RAYS) + 1, 10, 2
N_WEIGHTS = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT
MAX_SPEED, ACCEL, TURN = 7.0, 0.35, 0.09


def unpack(genome):
    i = 0
    w1 = genome[..., i:i + N_IN * N_HID].reshape(genome.shape[:-1] + (N_IN, N_HID)); i += N_IN * N_HID
    b1 = genome[..., i:i + N_HID]; i += N_HID
    w2 = genome[..., i:i + N_HID * N_OUT].reshape(genome.shape[:-1] + (N_HID, N_OUT)); i += N_HID * N_OUT
    b2 = genome[..., i:i + N_OUT]
    return w1, b1, w2, b2


def think(genomes, inputs):
    """genomes: (P, N_WEIGHTS), inputs: (P, N_IN) -> (P, 2) in [-1, 1]."""
    w1, b1, w2, b2 = unpack(genomes)
    h = np.tanh(np.einsum("pi,pih->ph", inputs, w1) + b1)
    return np.tanh(np.einsum("ph,pho->po", h, w2) + b2)


def sense(track, pos, heading, step=4):
    """Distance to the edge of the road along each ray, scaled to [0, 1]. Shape (P, rays)."""
    angles = heading[:, None] + RAYS[None]                                  # (P, R)
    dists = np.arange(step, RAY_LEN + step, step)                          # (S,)
    xs = pos[:, None, None, 0] + np.cos(angles)[..., None] * dists        # (P, R, S)
    ys = pos[:, None, None, 1] + np.sin(angles)[..., None] * dists
    road = track.on_road(np.stack([xs, ys], -1))
    first_off = np.where(road.all(-1), len(dists), np.argmin(road, axis=-1))
    return first_off * step / RAY_LEN


@dataclass
class Race:
    track: object
    genomes: np.ndarray
    max_steps: int = 1500
    pos: np.ndarray = field(init=False)
    heading: np.ndarray = field(init=False)
    speed: np.ndarray = field(init=False)
    alive: np.ndarray = field(init=False)
    progress: np.ndarray = field(init=False)     # centre-line samples travelled (can exceed one lap)
    steps: int = field(init=False, default=0)

    def __post_init__(self):
        p = len(self.genomes)
        self.pos = np.repeat(self.track.start[None], p, axis=0).astype(float)
        self.heading = np.full(p, self.track.start_heading)
        self.speed = np.zeros(p)
        self.alive = np.ones(p, bool)
        self.progress = np.zeros(p)
        self.idx = self.track.nearest_index(self.pos)
        self.finish_step = np.full(p, np.inf)

    def step(self):
        a = self.alive
        if not a.any() or self.steps >= self.max_steps:
            return False
        inputs = np.column_stack([sense(self.track, self.pos[a], self.heading[a]), self.speed[a] / MAX_SPEED])
        out = think(self.genomes[a], inputs)
        self.heading[a] += out[:, 0] * TURN * np.minimum(1, self.speed[a] / 2 + 0.3)
        self.speed[a] = np.clip(self.speed[a] + out[:, 1] * ACCEL, 0.5, MAX_SPEED)
        self.pos[a] += np.column_stack([np.cos(self.heading[a]), np.sin(self.heading[a])]) * self.speed[a, None]
        n = len(self.track.centre)
        new_idx = self.track.nearest_index(self.pos[a])
        delta = (new_idx - self.idx[a] + n // 2) % n - n // 2           # signed, wraps around the loop
        self.progress[a] += delta
        self.idx[a] = new_idx
        crashed = ~self.track.on_road(self.pos[a])
        backwards = self.progress[a] < -5
        alive_idx = np.flatnonzero(a)
        lapped = self.progress[alive_idx] >= 2 * n                      # two laps: done
        self.finish_step[alive_idx[lapped]] = self.steps
        self.alive[alive_idx[crashed | backwards | lapped]] = False
        self.steps += 1
        return True

    def run(self):
        while self.step():
            pass
        return self.fitness()

    def fitness(self):
        """Laps completed (fraction), with a small bonus for finishing two laps quickly."""
        n = len(self.track.centre)
        laps = self.progress / n
        bonus = np.where(np.isfinite(self.finish_step), 1 - self.finish_step / self.max_steps, 0)
        return laps + bonus


class Evolution:
    def __init__(self, population=60, elite=6, sigma=0.25, seed=0):
        self.rng = np.random.default_rng(seed)
        self.population, self.elite, self.sigma = population, elite, sigma
        self.genomes = self.rng.standard_normal((population, N_WEIGHTS)) * 0.8
        self.generation = 0
        self.best_history, self.mean_history = [], []
        self.champion = self.genomes[0].copy()

    def next_generation(self, fitness):
        order = np.argsort(-fitness)
        self.best_history.append(float(fitness[order[0]]))
        self.mean_history.append(float(fitness.mean()))
        self.champion = self.genomes[order[0]].copy()
        parents = self.genomes[order[: max(self.elite, self.population // 5)]]
        kids = [self.genomes[i].copy() for i in order[: self.elite]]          # elites survive unchanged
        while len(kids) < self.population:
            a, b = parents[self.rng.integers(len(parents), size=2)]
            mask = self.rng.random(N_WEIGHTS) < 0.5                          # uniform crossover
            child = np.where(mask, a, b) + self.rng.standard_normal(N_WEIGHTS) * self.sigma * (self.rng.random(N_WEIGHTS) < 0.2)
            kids.append(child)
        self.genomes = np.array(kids)
        self.generation += 1

    def train(self, tracks, generations, log=None):
        for _ in range(generations):
            fit = np.mean([Race(t, self.genomes).run() for t in tracks], axis=0)
            self.next_generation(fit)
            if log:
                log(self.generation, self.best_history[-1], self.mean_history[-1])
        return self.champion


def save_champion(path, genome, generation=0, note=""):
    """Write one brain to a small .npz file (weights plus a little metadata)."""
    np.savez(path, genome=np.asarray(genome, float), generation=generation, note=note,
             shape=np.array([N_IN, N_HID, N_OUT]))


def load_champion(path):
    """(genome, generation). Refuses files made for a different network shape."""
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(int(v) for v in data["shape"])
        if shape != (N_IN, N_HID, N_OUT):
            raise ValueError(f"{path} is for a {shape} network, this build uses {(N_IN, N_HID, N_OUT)}")
        genome = data["genome"]
        if genome.shape != (N_WEIGHTS,):
            raise ValueError(f"{path} has {genome.size} weights, expected {N_WEIGHTS}")
        return genome, int(data["generation"])
