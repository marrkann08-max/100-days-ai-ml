"""Growth and healing strip + error curve for a trained model.

Grows from one cell, cuts a hole at step 150 and the right half off at step
300, and records the error against the target at every step. Writes
assets/preview.png and results/regrowth.md.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from regrow.model import CellularAutomaton, damage_circle, seed, to_image
from regrow.targets import SIZE, TARGETS

ROOT = Path(__file__).parent
SNAPSHOTS = {0: "seed", 15: "step 15", 40: "step 40", 149: "grown (149)", 150: "hole cut",
             200: "healing (200)", 300: "half cut off", 420: "healed (420)", 1000: "step 1000"}


def main(name="flower"):
    torch.manual_seed(0)
    ca = CellularAutomaton()
    ca.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt"))
    target = TARGETS[name]()
    x = seed(1, SIZE)
    errors, frames = [], {}
    with torch.no_grad():
        for step in range(1001):
            if step == 150:
                x = damage_circle(x, SIZE // 2, SIZE // 2 - 3, 6)
            if step == 300:
                x = x.clone()
                x[..., :, SIZE // 2:] = 0
            if step in SNAPSHOTS:
                frames[step] = to_image(x)
            errors.append(float(((x[0, :4].detach().clamp(0, 1).permute(1, 2, 0).numpy() - target) ** 2).mean()))
            x = ca(x, 1)
    tile, pad = 128, 26
    font = ImageFont.load_default(size=14)
    out = Image.new("RGB", (tile * len(frames), tile + pad), (16, 18, 24))
    d = ImageDraw.Draw(out)
    for i, (step, img) in enumerate(sorted(frames.items())):
        out.paste(Image.fromarray(img).resize((tile, tile), Image.NEAREST), (i * tile, 0))
        d.text((i * tile + 6, tile + 5), SNAPSHOTS[step], fill=(180, 190, 210), font=font)
    (ROOT / "assets").mkdir(exist_ok=True)
    out.save(ROOT / "assets" / "preview.png")
    e = np.array(errors)
    rows = [("fully grown (step 149)", e[149]), ("right after the hole (150)", e[151]),
            ("50 steps later (200)", e[200]), ("right after cutting in half (300)", e[301]),
            ("60 steps later (360)", e[360]), ("120 steps later (420)", e[420]), ("long after (1000)", e[1000])]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "regrowth.md").write_text(
        "| Moment | Error vs. target (MSE) |\n| --- | --- |\n" + "\n".join(f"| {a} | {b:.4f} |" for a, b in rows) + "\n",
        encoding="utf-8")
    for a, b in rows:
        print(f"{a:<36} {b:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
