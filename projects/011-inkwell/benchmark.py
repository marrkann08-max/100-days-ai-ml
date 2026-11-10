"""Can the search recover a hidden recipe from its texture alone?

For each built-in recipe: grow a target from one set of random drops, hide the
recipe, run the search (which grows its candidates from *different* drops), and
compare what it finds with the truth. Writes results/benchmark.md and
results/benchmark.png.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inkwell.chemistry import RECIPES, colourise, grow_many
from inkwell.search import HIGH, LOW, find_recipe

OUT = Path(__file__).parent / "results"


def main():
    OUT.mkdir(exist_ok=True)
    targets = grow_many([r.feed for r in RECIPES], [r.kill for r in RECIPES], size=96, steps=3000, seed=99)
    rows, tiles = [], []
    for recipe, target in zip(RECIPES, targets):
        print(f"\n== {recipe.name}")
        res = find_recipe(target, generations=10, population=16, seed=0)
        err = np.abs(np.array([res.feed - recipe.feed, res.kill - recipe.kill])) / (HIGH - LOW)
        rows.append((recipe, res, err))
        tiles.append((recipe.name, target, res.field))
    write_table(rows)
    write_figure(tiles)


def write_table(rows):
    lines = ["| Recipe | True feed / kill | Found feed / kill | Error (% of search range) | Texture distance | Time |",
             "| --- | --- | --- | --- | --- | --- |"]
    for recipe, res, err in rows:
        lines.append(f"| {recipe.name} | {recipe.feed:.4f} / {recipe.kill:.4f} | {res.feed:.4f} / {res.kill:.4f} "
                     f"| {100 * err[0]:.1f}% / {100 * err[1]:.1f}% | {res.score:.3f} | {res.seconds:.0f}s |")
    mean = np.mean([e for _, _, e in rows], axis=0)
    lines.append(f"\nMean error: feed {100 * mean[0]:.1f}%, kill {100 * mean[1]:.1f}% of the search range.")
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def write_figure(tiles):
    s, pad = 160, 24
    font = ImageFont.load_default(size=15)
    img = Image.new("RGB", (len(tiles) * s, 2 * s + 2 * pad), (16, 16, 22))
    d = ImageDraw.Draw(img)
    for i, (name, target, found) in enumerate(tiles):
        for j, field in enumerate((target, found)):
            tile = Image.fromarray(colourise(field, "reef")).resize((s, s), Image.BICUBIC)
            img.paste(tile, (i * s, pad + j * (s + pad)))
        d.text((i * s + 6, 4), f"{name}: target", fill=(180, 190, 210), font=font)
        d.text((i * s + 6, s + pad + 4), "found by search", fill=(255, 200, 120), font=font)
    img.save(OUT / "benchmark.png")


if __name__ == "__main__":
    main()
