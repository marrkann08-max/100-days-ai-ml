"""Run the creature search, save the distinct gliders it finds, and measure how rare they are.

Writes creatures/*.npz (loaded by the app), results/benchmark.md and assets/preview.png.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lenia.search import evaluate, lifetime, random_genome, search
from lenia.world import World
from lenia.colours import colourise

ROOT = Path(__file__).parent


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "creatures").mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    fates = Counter(evaluate(random_genome(rng))[1]["fate"] for _ in range(200))
    found, history = search(generations=12, population=20, seed=0,
                            log=lambda g, b, i: print(f"gen {g}: best {b:.2f} ({i['fate']})", flush=True))
    found.sort(key=lambda f: -f[0])
    kept = []
    for score, info, g in found:
        if any(abs(g.rule.mu - k.rule.mu) < 0.008 and abs(g.rule.sigma - k.rule.sigma) < 0.002 for _, _, k in kept):
            continue
        if lifetime(g.rule, g.patch, max_steps=1500) is not None:
            continue                                  # looked alive at 300 steps but doesn't last
        kept.append((score, info, g))
        if len(kept) == 6:
            break
    for i, (score, info, g) in enumerate(kept):
        np.savez(ROOT / "creatures" / f"creature_{i + 1}.npz", patch=g.patch, mu=g.rule.mu, sigma=g.rule.sigma,
                 radius=g.rule.radius, dt=g.rule.dt, rings=np.array(g.rule.rings))
    lines = ["## How rare are creatures?", "", "200 random rules and starting blobs, each run for 300 steps:", "",
             "| Fate | Share |", "| --- | --- |"]
    for fate in ("died", "spread", "scattered", "still", "glider"):
        lines.append(f"| {fate} | {fates.get(fate, 0) / 200:.0%} |")
    lines += ["", f"## Search: 12 generations × 20 genomes", "",
              f"Genomes scored as compact gliders during the search: {len(found)}; distinct species kept: {len(kept)}.", "",
              "| Creature | mu | sigma | kernel rings | mass | distance travelled in 270 steps |", "| --- | --- | --- | --- | --- | --- |"]
    for i, (score, info, g) in enumerate(kept):
        rings = ", ".join(f"{r:.2f}" for r in g.rule.rings)
        lines.append(f"| {i + 1} | {g.rule.mu:.3f} | {g.rule.sigma:.4f} | {rings} | {info['mass']:.0f} | {info['travelled']:.0f} cells |")
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    preview(kept)


def preview(kept):
    tile, frames = 160, 4
    font = ImageFont.load_default(size=14)
    out = Image.new("RGB", (tile * frames, (tile + 22) * min(3, len(kept))), (8, 10, 16))
    d = ImageDraw.Draw(out)
    for r, (_, info, g) in enumerate(kept[:3]):
        w = World(g.rule, 80)
        w.place(g.patch)
        for f in range(frames):
            w.step(40 if f else 60)
            out.paste(Image.fromarray(colourise(w.a)).resize((tile, tile), Image.BICUBIC), (f * tile, r * (tile + 22)))
        d.text((6, r * (tile + 22) + tile + 4), f"creature {r + 1}: mu {g.rule.mu:.3f}, sigma {g.rule.sigma:.4f}, "
               f"{len(g.rule.rings)} kernel rings  (frames 40 steps apart)", fill=(180, 190, 210), font=font)
    out.save(ROOT / "assets" / "preview.png")


if __name__ == "__main__":
    main()
