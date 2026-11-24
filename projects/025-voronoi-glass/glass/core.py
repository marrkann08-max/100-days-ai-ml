"""Stained glass from Voronoi cells.

1. Detail map: how much the picture changes around each pixel (blurred edge strength).
2. Seeds: scatter n points, more of them where there's detail.
3. Weighted Lloyd relaxation: assign every pixel to its nearest seed (its Voronoi
   cell), then move each seed to the detail-weighted centre of its cell. Repeat.
   This is k-means on pixel positions, with each pixel weighted by its detail, so it
   settles into even, rounded cells that are small where the picture is busy.
4. Paint each cell its average colour, and draw dark "lead" where cells meet.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import cKDTree


def detail_map(img, blur=2.0, strength=2.0):
    grey = img.mean(-1)
    g = np.hypot(sobel(grey, 0), sobel(grey, 1))
    g = gaussian_filter(g, blur)
    g = g / (g.max() + 1e-9)
    return 0.05 + g ** (1 / strength)               # never zero, so flat areas still get some cells


def initial_seeds(weights, n, rng):
    h, w = weights.shape
    p = (weights / weights.sum()).ravel()
    idx = rng.choice(h * w, n, replace=False, p=p)
    return np.column_stack([idx % w, idx // w]).astype(float) + rng.random((n, 2))


def lloyd(seeds, weights, iters=10):
    h, w = weights.shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(float) + 0.5
    wt = weights.ravel()
    labels = None
    for _ in range(iters):
        labels = cKDTree(seeds).query(pts)[1]
        tot = np.bincount(labels, wt, len(seeds))
        cx = np.bincount(labels, wt * pts[:, 0], len(seeds))
        cy = np.bincount(labels, wt * pts[:, 1], len(seeds))
        ok = tot > 0
        seeds[ok] = np.column_stack([cx[ok] / tot[ok], cy[ok] / tot[ok]])
    labels = cKDTree(seeds).query(pts)[1]
    return seeds, labels.reshape(h, w)


def paint(img, labels, n, lead=(22, 20, 26), lead_width=1, glow=0.12):
    """Average colour per cell, lead lines between cells, and a slight light-through-glass glow."""
    flat = img.reshape(-1, 3)
    lab = labels.ravel()
    count = np.bincount(lab, minlength=n)[:, None]
    mean = np.stack([np.bincount(lab, flat[:, c], n) for c in range(3)], 1) / np.maximum(count, 1)
    out = mean[labels]
    # brighten cell centres a little, like light through glass
    edge = (labels != np.roll(labels, 1, 0)) | (labels != np.roll(labels, 1, 1))
    if lead_width > 1:
        from scipy.ndimage import binary_dilation
        edge = binary_dilation(edge, iterations=lead_width - 1)
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~edge)
    out = np.clip(out * (1 + glow * np.minimum(dist / 6, 1))[..., None], 0, 1)
    out[edge] = np.array(lead) / 255
    return out


def stained_glass(img, n=600, iters=10, weighted=True, seed=0, lead_width=1):
    rng = np.random.default_rng(seed)
    weights = detail_map(img) if weighted else np.ones(img.shape[:2])
    seeds = initial_seeds(weights, n, rng)
    seeds, labels = lloyd(seeds, weights, iters)
    return paint(img, labels, n, lead_width=lead_width), labels


def flat_fill(img, labels, n):
    """Each cell's average colour without lead or glow: used to measure how well cells fit the picture."""
    flat = img.reshape(-1, 3)
    lab = labels.ravel()
    count = np.bincount(lab, minlength=n)[:, None]
    mean = np.stack([np.bincount(lab, flat[:, c], n) for c in range(3)], 1) / np.maximum(count, 1)
    return mean[labels]
