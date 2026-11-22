"""A deep-sea colour map for Lenia fields (0 -> dark blue, 1 -> pale gold)."""
import numpy as np

STOPS = [(0.0, (6, 8, 20)), (0.25, (20, 50, 110)), (0.5, (40, 160, 170)), (0.75, (190, 230, 160)), (1.0, (255, 245, 200))]


def colourise(a):
    xs = [s[0] for s in STOPS]
    out = np.empty(a.shape + (3,), np.uint8)
    for c in range(3):
        out[..., c] = np.interp(a, xs, [s[1][c] for s in STOPS])
    return out
