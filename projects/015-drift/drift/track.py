"""Tracks: a closed centre line with a width, rasterised to a grid of road / not road."""
import numpy as np
from PIL import Image, ImageDraw

W, H = 900, 640


class Track:
    def __init__(self, points, width=56, size=(W, H)):
        pts = np.asarray(points, float)
        self.width = width
        self.size = size
        self.centre = resample(pts, 600)
        img = Image.new("L", size, 0)
        d = ImageDraw.Draw(img)
        loop = [tuple(p) for p in np.vstack([self.centre, self.centre[:1]])]
        d.line(loop, fill=255, width=int(width))
        for x, y in self.centre:                     # round the joints
            r = width / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        self.road = np.asarray(img) > 0             # [y, x]
        seg = np.linalg.norm(np.diff(np.vstack([self.centre, self.centre[:1]]), axis=0), axis=1)
        self.length = float(seg.sum())
        start_dir = self.centre[1] - self.centre[0]
        self.start = self.centre[0].copy()
        self.start_heading = float(np.arctan2(start_dir[1], start_dir[0]))

    def on_road(self, xy):
        xy = np.asarray(xy)
        x = np.clip(xy[..., 0].astype(int), 0, self.size[0] - 1)
        y = np.clip(xy[..., 1].astype(int), 0, self.size[1] - 1)
        inside = (xy[..., 0] >= 0) & (xy[..., 0] < self.size[0]) & (xy[..., 1] >= 0) & (xy[..., 1] < self.size[1])
        return inside & self.road[y, x]

    def nearest_index(self, xy):
        """Index of the closest centre-line sample for each position."""
        d = ((np.asarray(xy)[:, None, :] - self.centre[None]) ** 2).sum(-1)
        return d.argmin(axis=1)


def resample(points, n):
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1])])


def random_track(seed=0, size=(W, H), bumps=9):
    """A smooth random loop: a circle with its radius wobbled by a few sine waves."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = np.ones_like(t)
    for k in range(2, bumps):
        r += rng.uniform(-0.35, 0.35) / k * np.sin(k * t + rng.uniform(0, 2 * np.pi))
    r = np.clip(r, 0.45, None)
    cx, cy = size[0] / 2, size[1] / 2
    return np.column_stack([cx + r * np.cos(t) * size[0] * 0.36, cy + r * np.sin(t) * size[1] * 0.34])
