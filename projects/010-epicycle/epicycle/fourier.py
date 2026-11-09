"""Discrete Fourier series of a closed 2D path, written out by hand.

A path is a list of points, treated as complex numbers z = x + iy. Its discrete
Fourier transform turns it into a set of circles: circle k spins k times per
loop, with radius |c_k| and starting angle arg(c_k). Chaining the circles tip
to tail and following the last tip redraws the path.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Circle:
    freq: int        # turns per loop (negative = clockwise)
    radius: float
    phase: float     # starting angle in radians


def resample(points, n=256):
    """Spread n points evenly along a closed path, by arc length."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        raise ValueError("a path needs at least two points")
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] == 0:
        raise ValueError("all points are the same")
    targets = np.linspace(0.0, cum[-1], n, endpoint=False)
    x = np.interp(targets, cum, closed[:, 0])
    y = np.interp(targets, cum, closed[:, 1])
    return np.column_stack([x, y])


def dft(points):
    """Fourier coefficients c_k for k = 0..N-1 (same as np.fft.fft(z) / N)."""
    z = np.asarray(points, dtype=float) @ np.array([1.0, 1j])
    n = len(z)
    k = np.arange(n)
    # c_k = (1/N) * sum_t z_t * e^(-2*pi*i*k*t/N)
    return (z[None, :] * np.exp(-2j * np.pi * np.outer(k, k) / n)).sum(axis=1) / n


def circles(points, keep=None):
    """Turn a path into circles, biggest first. keep limits how many are used."""
    coeffs = dft(points)
    n = len(coeffs)
    freqs = np.arange(n)
    freqs = np.where(freqs > n // 2, freqs - n, freqs)   # signed frequencies
    order = np.argsort(-np.abs(coeffs), kind="stable")
    out = [Circle(int(freqs[i]), float(abs(coeffs[i])), float(np.angle(coeffs[i]))) for i in order]
    return out if keep is None else out[:keep]


def energy_kept(points, chain):
    """Share of the path's energy carried by the chain (Parseval: energy = sum of |c_k|^2).

    The constant term (k = 0) only says where the shape sits, so it is left out.
    1.0 means the chain holds every wiggle of the path.
    """
    total = sum(c.radius ** 2 for c in circles(points) if c.freq != 0)
    if total == 0:
        return 1.0
    return float(sum(c.radius ** 2 for c in chain if c.freq != 0) / total)


def tips(chain, t):
    """Tip positions of each circle in the chain at time t in [0, 1)."""
    pos = 0j
    out = [pos]
    for c in chain:
        pos += c.radius * np.exp(1j * (2 * np.pi * c.freq * t + c.phase))
        out.append(pos)
    return np.array(out)


def reconstruct(chain, n):
    """The path drawn by the chain, sampled at n evenly spaced times."""
    t = np.arange(n) / n
    freqs = np.array([c.freq for c in chain])
    amp = np.array([c.radius * np.exp(1j * c.phase) for c in chain])
    z = (amp[None, :] * np.exp(2j * np.pi * np.outer(t, freqs))).sum(axis=1)
    return np.column_stack([z.real, z.imag])


def error(points, chain):
    """Mean distance between the path and the chain's drawing of it."""
    pts = np.asarray(points, dtype=float)
    return float(np.linalg.norm(reconstruct(chain, len(pts)) - pts, axis=1).mean())


def to_svg(chain, n=600, size=800, stroke="#ffbe5a"):
    """The chain's drawing as a standalone SVG document, scaled to fit a size x size canvas."""
    pts = reconstruct(chain, n)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = float(max(hi - lo)) or 1.0
    scale = 0.9 * size / span
    pts = (pts - (lo + hi) / 2) * scale + size / 2
    d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in pts) + " Z"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">'
            f'<rect width="100%" height="100%" fill="#0c0e16"/>'
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="3" stroke-linejoin="round"/></svg>')
