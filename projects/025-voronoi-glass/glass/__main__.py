"""Voronoi Glass command line.

    python -m glass photo.jpg glass.png --cells 900 --lead 2
    python -m glass photo.jpg glass.svg          # vector output: sharp at any size, ready to print or cut
    python -m glass --demo                       # render the three built-in scenes to demo/
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .core import stained_glass, to_svg
from .scenes import SCENES


def save(arr, path):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(prog="glass", description="Turn a picture into stained glass.")
    ap.add_argument("image", nargs="?")
    ap.add_argument("out", nargs="?", default="glass.png")
    ap.add_argument("--cells", type=int, default=800, help="number of glass pieces")
    ap.add_argument("--lead", type=int, default=2, help="lead line width in pixels")
    ap.add_argument("--uniform", action="store_true", help="same-sized cells everywhere (ignore detail)")
    ap.add_argument("--max-size", type=int, default=900, help="shrink big photos to this many pixels across")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        Path("demo").mkdir(exist_ok=True)
        for name, make in SCENES.items():
            out, _ = stained_glass(make(), a.cells, weighted=not a.uniform, lead_width=a.lead)
            save(out, Path("demo") / f"{name}.png")
            print("wrote", Path("demo") / f"{name}.png")
        return
    if not a.image:
        ap.error("give an image, or --demo")
    img = Image.open(a.image).convert("RGB")
    img.thumbnail((a.max_size, a.max_size))
    pixels = np.asarray(img, float) / 255
    if a.out.lower().endswith(".svg"):
        Path(a.out).write_text(to_svg(pixels, a.cells, weighted=not a.uniform, lead_width=a.lead), encoding="utf-8")
    else:
        out, _ = stained_glass(pixels, a.cells, weighted=not a.uniform, lead_width=a.lead)
        save(out, a.out)
    print("wrote", a.out)


main()
