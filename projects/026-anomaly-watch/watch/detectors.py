"""Three ways to notice that something is wrong in a video, all trained only on normal frames.

FrameDiff   - how much changed since the previous frame. Catches motion; misses
              anything that stops moving; trips on flicker.
Background  - distance from the average normal frame. Catches anything new,
              moving or not; trips on any lighting change.
PCA         - learn the few "directions" normal frames vary along (overall
              brightness, a lamp switching on, a door's shadow...). A new frame is
              projected onto them; whatever they can't reconstruct is the anomaly.
              Lighting changes it has seen are explained away; a stranger isn't.

Frames are shrunk to 40 x 30 greyscale first: plenty for "is there a person", and fast.
"""
import numpy as np

SHAPE = (30, 40)


def prepare(frame):
    """Any image (H, W[, 3]) in [0, 1] or uint8 -> (1200,) float vector."""
    a = np.asarray(frame, float)
    if a.max() > 1.5:
        a = a / 255
    if a.ndim == 3:
        a = a.mean(-1)
    h, w = a.shape
    ys = (np.arange(SHAPE[0]) * h / SHAPE[0]).astype(int)
    xs = (np.arange(SHAPE[1]) * w / SHAPE[1]).astype(int)
    # area-average by block means for a cleaner shrink
    small = np.add.reduceat(np.add.reduceat(a, ys, axis=0), xs, axis=1)
    counts = np.add.reduceat(np.add.reduceat(np.ones_like(a), ys, axis=0), xs, axis=1)
    return (small / counts).ravel()


class FrameDiff:
    name = "frame difference"

    def fit(self, frames):
        self.prev = None
        return self

    def score(self, x):
        s = 0.0 if self.prev is None else float(np.abs(x - self.prev).mean())
        self.prev = x
        return s


class Background:
    name = "average background"

    def fit(self, frames):
        self.mean = np.mean(frames, 0)
        return self

    def score(self, x):
        return float(np.abs(x - self.mean).mean())


class PCA:
    name = "PCA"

    def __init__(self, components=8):
        self.k = components

    def fit(self, frames):
        x = np.asarray(frames)
        self.mean = x.mean(0)
        # principal directions from the SVD of the centred data (written out, no sklearn)
        _, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.basis = vt[: self.k]
        self.explained = (s[: self.k] ** 2).sum() / (s ** 2).sum()
        return self

    def residual(self, x):
        c = x - self.mean
        return c - self.basis.T @ (self.basis @ c)

    def score(self, x):
        return float(np.sqrt((self.residual(x) ** 2).mean()))

    def heatmap(self, x):
        return np.abs(self.residual(x)).reshape(SHAPE)


class Threshold:
    """Alarm when a score is far above what normal frames score (median + k * MAD, robust to outliers)."""

    def __init__(self, k=6.0):
        self.k = k

    def fit(self, scores):
        s = np.asarray(scores)
        self.median = np.median(s)
        self.mad = np.median(np.abs(s - self.median)) + 1e-9
        self.level = self.median + self.k * 1.4826 * self.mad
        return self

    def __call__(self, score):
        return score > self.level
