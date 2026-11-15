"""Synthetic hand-drawn doodles, so there's no dataset to download.

Each class is a recipe of strokes in a unit box. A "hand" then draws it:
random scale, rotation, shear and position, wobbly lines, overshoot at
corners, and sometimes a missing or extra bit, the way people actually draw.
"""
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["circle", "square", "triangle", "star", "heart", "spiral", "zigzag", "house", "smiley", "arrow",
           "lightning", "moon"]
GRID = 28


def _circle(t=np.linspace(0, 2 * np.pi, 40), r=0.4, cx=0.5, cy=0.5):
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def strokes(name, rng):
    if name == "circle":
        end = 2 * np.pi + rng.uniform(-0.3, 0.4)
        return [_circle(np.linspace(0, end, 40))]
    if name == "square":
        return [np.array([[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85], [0.15, 0.15]])]
    if name == "triangle":
        return [np.array([[0.5, 0.1], [0.9, 0.85], [0.1, 0.85], [0.5, 0.1]])]
    if name == "star":
        a = -np.pi / 2 + np.arange(6) * 4 * np.pi / 5
        return [np.column_stack([0.5 + 0.42 * np.cos(a), 0.52 + 0.42 * np.sin(a)])]
    if name == "heart":
        t = np.linspace(0, 2 * np.pi, 50)
        x = 16 * np.sin(t) ** 3
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return [np.column_stack([0.5 + x / 36, 0.48 - y / 36])]
    if name == "spiral":
        t = np.linspace(0, rng.uniform(3, 4.5) * np.pi, 80)
        r = 0.42 * t / t[-1]
        return [np.column_stack([0.5 + r * np.cos(t), 0.5 + r * np.sin(t)])]
    if name == "zigzag":
        n = rng.integers(4, 7)
        x = np.linspace(0.1, 0.9, n)
        return [np.column_stack([x, np.where(np.arange(n) % 2, 0.3, 0.7)])]
    if name == "house":
        return [np.array([[0.2, 0.45], [0.2, 0.9], [0.8, 0.9], [0.8, 0.45], [0.2, 0.45]]),
                np.array([[0.12, 0.5], [0.5, 0.1], [0.88, 0.5]]),
                np.array([[0.42, 0.9], [0.42, 0.68], [0.58, 0.68], [0.58, 0.9]])]
    if name == "smiley":
        mouth = np.linspace(0.2 * np.pi, 0.8 * np.pi, 15)
        return [_circle(), _circle(r=0.25, cy=0.5, t=mouth),
                _circle(r=0.03, cx=0.36, cy=0.38, t=np.linspace(0, 2 * np.pi, 8)),
                _circle(r=0.03, cx=0.64, cy=0.38, t=np.linspace(0, 2 * np.pi, 8))]
    if name == "arrow":
        return [np.array([[0.1, 0.5], [0.88, 0.5]]), np.array([[0.62, 0.25], [0.88, 0.5], [0.62, 0.75]])]
    if name == "lightning":
        return [np.array([[0.62, 0.05], [0.3, 0.52], [0.58, 0.5], [0.36, 0.95]])]
    if name == "moon":
        outer = _circle(np.linspace(0.5 * np.pi, 1.5 * np.pi, 25))
        inner = _circle(np.linspace(1.5 * np.pi, 0.5 * np.pi, 25), r=0.3, cx=0.62)
        inner[:, 1] = 0.5 + (inner[:, 1] - 0.5) * 0.4 / 0.3
        return [np.vstack([outer, inner])]
    raise KeyError(name)


def wobble(stroke, rng, amount):
    """Densify a stroke and add smooth, hand-like noise."""
    seg = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(8, int(cum[-1] * 60))
    t = np.linspace(0, cum[-1], n)
    pts = np.column_stack([np.interp(t, cum, stroke[:, 0]), np.interp(t, cum, stroke[:, 1])])
    noise = np.cumsum(rng.normal(0, amount, (n, 2)), axis=0)
    noise -= np.linspace(0, 1, n)[:, None] * noise[-1]          # drift back so ends stay close
    return pts + noise


def hand_drawn(name, rng):
    out = []
    ang = rng.normal(0, 0.18)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    shear = np.array([[1, rng.normal(0, 0.1)], [rng.normal(0, 0.1), 1]])
    scale = rng.uniform(0.7, 1.1) * np.array([rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)])
    shift = rng.normal(0, 0.05, 2)
    for s in strokes(name, rng):
        s = (s - 0.5) @ (rot @ shear).T * scale + 0.5 + shift
        out.append(wobble(s, rng, rng.uniform(0.002, 0.006)))
    return out


def rasterise(stroke_list, size=GRID, width=None):
    """Draw strokes (any coordinates) centred and scaled into a size x size image in [0, 1].

    The same function handles synthetic doodles and mouse drawings, so both look
    alike to the classifier.
    """
    pts = np.vstack([s for s in stroke_list if len(s)])
    lo, hi = pts.min(0), pts.max(0)
    span = max((hi - lo).max(), 1e-6)
    big = size * 4
    img = Image.new("L", (big, big), 0)
    d = ImageDraw.Draw(img)
    w = width or max(3, big // 18)
    for s in stroke_list:
        if len(s) < 2:
            continue
        p = (s - (lo + hi) / 2) / span * (big * 0.78) + big / 2
        d.line([tuple(q) for q in p], fill=255, width=w, joint="curve")
    return np.asarray(img.resize((size, size), Image.BILINEAR), np.float32) / 255


def first_part(stroke_list, fraction):
    """The first `fraction` of the ink, in drawing order (what exists mid-drawing)."""
    keep = int(round(sum(len(s) for s in stroke_list) * fraction))
    out = []
    for s in stroke_list:
        if keep <= 1:
            break
        out.append(s[:keep])
        keep -= len(s)
    return out


def dataset(per_class=500, seed=0, partial_share=0.0):
    """Rasterised doodles and labels. With partial_share > 0, that share of the
    examples is cut off part-way (30-90% of the ink), so the model also learns
    to recognise drawings that aren't finished yet."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    for label, name in enumerate(CLASSES):
        for _ in range(per_class):
            d = hand_drawn(name, rng)
            if rng.random() < partial_share:
                d = first_part(d, rng.uniform(0.3, 0.9))
            x.append(rasterise(d, width=int(rng.integers(3, 8))).ravel())
            y.append(label)
    return np.array(x), np.array(y)
