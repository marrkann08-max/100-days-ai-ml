"""Procedural 'photos' for training and testing: smooth gradients, shapes, texture and sensor noise.

Real camera photos would be better; these keep the repository free of images
while still having the smooth areas and fine noise that matter for detection.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def photo(seed, size=128):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, size)
    a, b = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
    ang = rng.uniform(0, np.pi)
    ramp = np.cos(ang) * t[None, :] + np.sin(ang) * t[:, None]
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-9)
    img = a * (1 - ramp[..., None]) + b * ramp[..., None]
    pil = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(pil)
    for _ in range(rng.integers(3, 9)):
        x0, y0 = rng.uniform(-20, size, 2)
        w, h = rng.uniform(10, 70, 2)
        col = tuple(int(v) for v in rng.uniform(0, 255, 3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x0, y0, x0 + w, y0 + h], fill=col)
    pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 2.0)))
    x = np.asarray(pil, float)
    x += rng.normal(0, rng.uniform(0.6, 2.5), x.shape)                 # sensor noise
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def random_message(rng, n_bytes):
    return bytes(rng.integers(32, 127, n_bytes).astype(np.uint8))
