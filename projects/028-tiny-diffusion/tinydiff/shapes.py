"""2D datasets: point clouds in the shape of things, roughly within [-1.5, 1.5]."""
import numpy as np


def spiral(n, rng):
    t = np.sqrt(rng.random(n)) * 3 * np.pi
    pts = np.column_stack([t * np.cos(t), t * np.sin(t)]) / (3 * np.pi) * 1.3
    return pts + rng.normal(0, 0.03, pts.shape)


def moons(n, rng):
    a = rng.random(n) * np.pi
    top = rng.random(n) < 0.5
    x = np.where(top, np.cos(a), 1 - np.cos(a)) - 0.5
    y = np.where(top, np.sin(a), 0.5 - np.sin(a)) - 0.25
    return np.column_stack([x, y]) * 1.1 + rng.normal(0, 0.05, (n, 2))


def heart(n, rng):
    t = rng.random(n) * 2 * np.pi
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    pts = np.column_stack([x, y]) / 13
    return pts + rng.normal(0, 0.04, pts.shape)


def rings(n, rng):
    r = rng.choice([0.4, 0.8, 1.2], n)
    t = rng.random(n) * 2 * np.pi
    return np.column_stack([r * np.cos(t), r * np.sin(t)]) + rng.normal(0, 0.03, (n, 2))


SHAPES = {"spiral": spiral, "moons": moons, "heart": heart, "rings": rings}


def sample(name, n, seed=0):
    return SHAPES[name](n, np.random.default_rng(seed)).astype(np.float32)
