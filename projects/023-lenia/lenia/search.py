"""Discovering creatures by evolution.

A genome is a rule (mu, sigma, kernel rings) plus a small starting blob
(a 20 x 20 patch of values). It's scored by running it:
  - dies (mass falls to nothing) or explodes (fills the world): score 0
  - survives and stays compact: points for staying alive and keeping its mass steady
  - moves: bonus for how far its centre travels (gliders are the prize)
The best genomes are mutated and recombined, generation after generation.
"""
from dataclasses import dataclass, replace

import numpy as np

from .world import Rule, World

PATCH = 20


@dataclass
class Genome:
    rule: Rule
    patch: np.ndarray


def random_genome(rng):
    rule = Rule(radius=13, mu=float(rng.uniform(0.1, 0.35)), sigma=float(rng.uniform(0.01, 0.06)),
                rings=tuple(np.round(rng.uniform(0.3, 1.0, int(rng.integers(1, 4))), 2)))
    yy, xx = np.indices((PATCH, PATCH)) - PATCH / 2
    blob = np.exp(-(xx ** 2 + yy ** 2) / (2 * rng.uniform(3, 7) ** 2))
    patch = np.clip(blob * rng.uniform(0.5, 1.2) + rng.normal(0, 0.25, (PATCH, PATCH)) * blob, 0, 1)
    return Genome(rule, patch)


def mutate(g, rng, scale=1.0):
    rule = replace(g.rule,
                   mu=float(np.clip(g.rule.mu + rng.normal(0, 0.01 * scale), 0.05, 0.45)),
                   sigma=float(np.clip(g.rule.sigma + rng.normal(0, 0.003 * scale), 0.005, 0.08)),
                   rings=tuple(float(np.clip(h + rng.normal(0, 0.05 * scale), 0.05, 1)) for h in g.rule.rings))
    patch = np.clip(g.patch + rng.normal(0, 0.05 * scale, g.patch.shape), 0, 1)
    return Genome(rule, patch)


def evaluate(g, steps=300, size=96):
    """(score, info dict). Runs the creature and watches its mass and centre."""
    w = World(g.rule, size)
    w.place(g.patch)
    m0 = None
    masses, path = [], []
    for t in range(steps):
        w.step()
        if t == 30:
            m0 = w.mass()
        if t >= 30 and t % 10 == 0:
            masses.append(w.mass())
            path.append(w.centre())
    masses = np.array(masses)
    if m0 is None or m0 < 5 or masses.min() < 5:
        return 0.0, {"fate": "died"}
    if (w.a > 0.1).mean() > 0.06 or masses.max() > 0.06 * size * size:
        return 0.0, {"fate": "spread"}             # filled the world: a pattern, not a creature
    if spread_radius(w) > 9:
        return 0.0, {"fate": "scattered"}          # broke into pieces or a loose cloud
    steadiness = 1 / (1 + masses.std() / masses.mean() * 10)
    p = np.array(path)
    step = (np.diff(p, axis=0) + size / 2) % size - size / 2               # wrap-aware movement
    travelled = float(np.linalg.norm(step.sum(0)))
    score = 1 + steadiness + min(travelled / 20, 3)
    return score, {"fate": "glider" if travelled > 10 else "still", "travelled": travelled,
                   "mass": float(masses.mean()), "steadiness": float(steadiness)}


def lifetime(rule, patch, max_steps=3000, size=96, check_every=50):
    """Steps until the creature dies or fills the world, or None if it lasts max_steps.

    The search only watches 300 steps, so a slow decay can slip through: one
    saved creature looked perfect at 300 and was gone by 350.
    """
    w = World(rule, size)
    w.place(patch)
    for t in range(check_every, max_steps + 1, check_every):
        w.step(check_every)
        if w.mass() < 5 or (w.a > 0.1).mean() > 0.06:
            return t
    return None


def spread_radius(w):
    """Root-mean-square distance of the mass from its centre (wrap-aware): small = one compact body."""
    c = w.centre()
    if np.isnan(c).any():
        return np.inf
    y, x = np.indices(w.a.shape)
    dx = (x - c[0] + w.size / 2) % w.size - w.size / 2
    dy = (y - c[1] + w.size / 2) % w.size - w.size / 2
    return float(np.sqrt((w.a * (dx ** 2 + dy ** 2)).sum() / w.a.sum()))


def search(generations=12, population=24, seed=0, log=None):
    rng = np.random.default_rng(seed)
    pop = [random_genome(rng) for _ in range(population)]
    found, history = [], []
    for gen in range(generations):
        scored = sorted(((evaluate(g) + (g,)) for g in pop), key=lambda s: -s[0])
        history.append((gen, scored[0][0], float(np.mean([s[0] for s in scored]))))
        for score, info, g in scored:
            if info["fate"] == "glider" and score > 2.5:
                found.append((score, info, g))
        if log:
            log(gen, scored[0][0], scored[0][1])
        elite = [g for _, _, g in scored[: population // 4]]
        pop = elite + [mutate(elite[int(rng.integers(len(elite)))], rng) for _ in range(population - len(elite) - 4)]
        pop += [random_genome(rng) for _ in range(4)]                       # fresh blood
    return found, history
