"""Procedural demo pictures (so the repo ships no photos): a sunset coast, a forest and a neon city."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 480, 320


def _grad(top, bottom, h=H, w=W):
    t = np.linspace(0, 1, h)[:, None, None]
    return (np.array(top) * (1 - t) + np.array(bottom) * t).repeat(w, 1)


def _noise(img, rng, amount=6):
    return np.clip(img + rng.normal(0, amount, img.shape), 0, 255)


def sunset(seed=0):
    rng = np.random.default_rng(seed)
    sky = _grad((40, 30, 90), (250, 140, 70))
    img = Image.fromarray(sky.astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse([300, 150, 380, 230], fill=(255, 220, 140))
    x = np.arange(W)
    ridge = 200 + 30 * np.sin(x / 50) + 15 * np.sin(x / 13 + 1)
    d.polygon([(0, H)] + list(zip(x, ridge)) + [(W, H)], fill=(70, 40, 80))
    d.rectangle([0, 250, W, H], fill=(30, 50, 100))
    for y in range(255, H, 6):
        d.line([(320 + rng.normal(0, 10), y), (360 + rng.normal(0, 10), y)], fill=(250, 180, 110), width=2)
    return _noise(np.asarray(img.filter(ImageFilter.GaussianBlur(1)), float), rng) / 255


def forest(seed=1):
    rng = np.random.default_rng(seed)
    img = Image.fromarray(_grad((170, 205, 215), (225, 235, 220)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for layer, (colour, y0, size) in enumerate([((110, 150, 130), 150, 50), ((60, 110, 70), 190, 70), ((30, 70, 40), 230, 90)]):
        for _ in range(14):
            cx = rng.uniform(-20, W + 20)
            h = size * rng.uniform(0.8, 1.3)
            d.polygon([(cx, y0 - h), (cx - h * 0.4, y0 + 20), (cx + h * 0.4, y0 + 20)], fill=colour)
        d.rectangle([0, y0 + 15, W, H], fill=colour)
    d.rectangle([0, 280, W, H], fill=(120, 90, 50))
    return _noise(np.asarray(img.filter(ImageFilter.GaussianBlur(1)), float), rng) / 255


def neon(seed=2):
    rng = np.random.default_rng(seed)
    img = Image.fromarray(_grad((10, 5, 30), (40, 10, 60)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(18):
        x0 = rng.uniform(0, W)
        w = rng.uniform(25, 60)
        top = rng.uniform(90, 240)
        d.rectangle([x0, top, x0 + w, H], fill=(20, 15, 40))
        for wy in np.arange(top + 8, H, 14):
            for wx in np.arange(x0 + 5, x0 + w - 5, 10):
                if rng.random() < 0.35:
                    d.rectangle([wx, wy, wx + 4, wy + 6], fill=[(255, 60, 200), (60, 230, 255), (255, 220, 90)][rng.integers(3)])
    d.rectangle([0, 290, W, H], fill=(255, 60, 200))
    return _noise(np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), float), rng) / 255


SCENES = {"sunset": sunset, "forest": forest, "neon": neon}
