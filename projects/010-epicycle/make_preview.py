"""Render assets/preview.png: one shape redrawn with 3, 8, 21 and 89 circles."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from epicycle import fourier
from epicycle.shapes import SHAPES

PANEL, COUNTS = 300, [3, 8, 21, 89]


def panel(path, keep):
    img = Image.new("RGB", (PANEL, PANEL + 40), (12, 14, 22))
    d = ImageDraw.Draw(img)
    off = np.array([PANEL / 2, PANEL / 2 + 10])
    chain = fourier.circles(path, keep=keep)
    d.line([tuple(p) for p in np.vstack([path, path[:1]]) + off], fill=(60, 64, 80), width=1)
    drawn = fourier.reconstruct(chain, 600) + off
    d.line([tuple(p) for p in np.vstack([drawn, drawn[:1]])], fill=(255, 190, 90), width=3)
    tips = fourier.tips(chain, 0.18)
    xy = np.column_stack([tips.real, tips.imag]) + off
    for c, (x, y) in zip(chain, xy[:-1]):
        if c.radius > 1:
            d.ellipse([x - c.radius, y - c.radius, x + c.radius, y + c.radius], outline=(70, 90, 130))
    d.line([tuple(p) for p in xy], fill=(150, 170, 210), width=1)
    font = ImageFont.load_default(size=18)
    d.text((14, PANEL + 8), f"{keep} circles   error {fourier.error(path, chain):.1f}px", fill=(150, 170, 210), font=font)
    return img


def main():
    path = fourier.resample(SHAPES["cat"]() * 250, 512)
    out = Image.new("RGB", (PANEL * len(COUNTS), PANEL + 40))
    for i, k in enumerate(COUNTS):
        out.paste(panel(path, k), (i * PANEL, 0))
    dest = Path(__file__).parent / "assets" / "preview.png"
    out.save(dest)
    print("saved", dest)


if __name__ == "__main__":
    main()
