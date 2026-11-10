"""Render assets/preview.png: six recipes grown from the same random drops."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inkwell.chemistry import RECIPES, Dish, colourise

SIZE, STEPS = 200, 6000
PALETTE = ["ink", "ember", "reef", "ink", "ember", "reef"]


def grow(recipe):
    d = Dish(SIZE, recipe, seed=7)
    rng = np.random.default_rng(3)
    for _ in range(10):
        d.drop(*rng.integers(0, SIZE, 2), radius=5)
    d.step(STEPS)
    return d.v


def main():
    font = ImageFont.load_default(size=16)
    out = Image.new("RGB", (SIZE * 3, (SIZE + 26) * 2), (16, 16, 22))
    for i, recipe in enumerate(RECIPES):
        tile = Image.fromarray(colourise(grow(recipe), PALETTE[i]))
        x, y = (i % 3) * SIZE, (i // 3) * (SIZE + 26)
        out.paste(tile, (x, y))
        ImageDraw.Draw(out).text((x + 8, y + SIZE + 4), f"{recipe.name}  F={recipe.feed} k={recipe.kill}",
                                 fill=(180, 190, 210), font=font)
        print("grew", recipe.name)
    dest = Path(__file__).parent / "assets" / "preview.png"
    out.save(dest)
    print("saved", dest)


if __name__ == "__main__":
    main()
