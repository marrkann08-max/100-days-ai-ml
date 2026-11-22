"""Lenia (Bert Wang-Chak Chan, 2019): the Game of Life made smooth.

Instead of cells that are on or off, every cell holds a value from 0 to 1.
Instead of counting 8 neighbours, each cell takes a weighted average over a
soft ring of radius R (the kernel). A growth function then says how the cell
changes: grow when the neighbourhood is "just right" (near mu), shrink
otherwise. Time steps are small (dt), so everything moves smoothly.

    A <- clip(A + dt * G(K * A), 0, 1),   G(u) = 2 * exp(-(u - mu)^2 / (2 sigma^2)) - 1

The convolution K * A is done with FFTs, so a 128 x 128 world steps in about a millisecond.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    radius: int = 13
    mu: float = 0.15
    sigma: float = 0.017
    dt: float = 0.1
    rings: tuple = (1.0,)           # relative heights of concentric kernel rings


def kernel(rule, size):
    """Soft ring(s) of radius R, normalised to sum to 1, laid out for FFT convolution."""
    y, x = np.indices((size, size))
    y = (y + size // 2) % size - size // 2
    x = (x + size // 2) % size - size // 2
    r = np.hypot(x, y) / rule.radius
    k = np.zeros((size, size))
    n = len(rule.rings)
    for i, h in enumerate(rule.rings):
        inside = (r >= i / n) & (r < (i + 1) / n)
        rr = r * n - i
        k += inside * h * np.exp(4 - 1 / np.maximum(rr * (1 - rr), 1e-9))     # smooth bump on each ring
    return np.fft.fft2(k / k.sum())


def growth(u, mu, sigma):
    return 2 * np.exp(-((u - mu) ** 2) / (2 * sigma ** 2)) - 1


class World:
    def __init__(self, rule=Rule(), size=128):
        self.rule, self.size = rule, size
        self.k = kernel(rule, size)
        self.a = np.zeros((size, size))

    def place(self, pattern, cx=None, cy=None):
        h, w = pattern.shape
        cx = self.size // 2 if cx is None else cx
        cy = self.size // 2 if cy is None else cy
        ys = (np.arange(h) + cy - h // 2) % self.size
        xs = (np.arange(w) + cx - w // 2) % self.size
        self.a[np.ix_(ys, xs)] = pattern

    def step(self, n=1):
        r = self.rule
        for _ in range(n):
            u = np.real(np.fft.ifft2(self.k * np.fft.fft2(self.a)))
            self.a = np.clip(self.a + r.dt * growth(u, r.mu, r.sigma), 0, 1)
        return self.a

    def mass(self):
        return float(self.a.sum())

    def centre(self):
        """Centre of mass on a wrapping world (circular mean in each direction)."""
        m = self.a.sum()
        if m < 1e-9:
            return np.array([np.nan, np.nan])
        ang = np.arange(self.size) * 2 * np.pi / self.size
        out = []
        for axis in (0, 1):
            w = self.a.sum(axis=1 - axis)
            out.append((np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) % (2 * np.pi)) * self.size / (2 * np.pi))
        return np.array(out[::-1])          # (x, y)
