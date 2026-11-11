"""Target pictures the cells learn to grow, drawn in code (no image files needed).

Each target is an RGBA float array of shape (SIZE, SIZE, 4) with premultiplied
colour, centred in the grid with empty space around it so there's room to grow.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

SIZE = 32          # grid size the automaton lives on
ART = 26           # the picture fits in this box
_SS = 8            # supersampling for smooth edges


def _finish(img):
    small = img.resize((ART, ART), Image.LANCZOS)
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    canvas.paste(small, ((SIZE - ART) // 2, (SIZE - ART) // 2))
    a = np.asarray(canvas, np.float32) / 255
    a[..., :3] *= a[..., 3:4]                     # premultiply colour by alpha
    return a


def flower():
    s = ART * _SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = s / 2
    d.rectangle([c - s * 0.025, c, c + s * 0.025, s * 0.98], fill=(70, 150, 70, 255))            # stem
    d.ellipse([c - s * 0.30, s * 0.70, c - s * 0.02, s * 0.82], fill=(90, 175, 80, 255))         # leaf
    for i in range(8):
        ang = i * math.pi / 4
        px, py = c + math.cos(ang) * s * 0.17, s * 0.36 + math.sin(ang) * s * 0.17
        r = s * 0.12
        d.ellipse([px - r, py - r, px + r, py + r], fill=(235, 90, 120, 255) if i % 2 else (245, 130, 150, 255))
    r = s * 0.10
    d.ellipse([c - r, s * 0.36 - r, c + r, s * 0.36 + r], fill=(250, 205, 70, 255))
    return _finish(img)


def butterfly():
    s = ART * _SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = s / 2
    for side in (-1, 1):
        x0, x1 = sorted([c, c + side * s * 0.47])
        d.ellipse([x0, s * 0.10, x1, s * 0.55], fill=(60, 120, 230, 255))        # upper wing
        x0, x1 = sorted([c, c + side * s * 0.36])
        d.ellipse([x0, s * 0.45, x1, s * 0.86], fill=(250, 160, 40, 255))        # lower wing
        ex = c + side * s * 0.25
        d.ellipse([ex - s * 0.07, s * 0.26, ex + s * 0.07, s * 0.40], fill=(255, 255, 255, 255))           # eye spot
    d.ellipse([c - s * 0.04, s * 0.12, c + s * 0.04, s * 0.88], fill=(40, 30, 30, 255))                     # body
    return _finish(img)


def gecko():
    s = ART * _SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    green, dark = (120, 200, 60, 255), (60, 120, 40, 255)
    d.ellipse([s * 0.38, s * 0.04, s * 0.62, s * 0.26], fill=green)                    # head
    d.ellipse([s * 0.36, s * 0.20, s * 0.64, s * 0.62], fill=green)                    # body
    d.line([(s * 0.5, s * 0.6), (s * 0.56, s * 0.78), (s * 0.44, s * 0.92)], fill=green, width=int(s * 0.07))  # tail
    for x0, y0, x1, y1 in [(0.40, 0.28, 0.18, 0.18), (0.60, 0.28, 0.82, 0.18), (0.40, 0.52, 0.18, 0.64), (0.60, 0.52, 0.82, 0.64)]:
        d.line([(s * x0, s * y0), (s * x1, s * y1)], fill=green, width=int(s * 0.06))  # legs
        d.ellipse([s * x1 - s * 0.05, s * y1 - s * 0.05, s * x1 + s * 0.05, s * y1 + s * 0.05], fill=dark)
    for y in (0.32, 0.42, 0.52):
        d.ellipse([s * 0.46, s * y, s * 0.54, s * (y + 0.05)], fill=dark)               # spots
    return _finish(img)


TARGETS = {"flower": flower, "butterfly": butterfly, "gecko": gecko}
