"""Detail-weighted vs. uniform cells: how faithfully does the glass keep the picture?

Error = mean colour difference between the picture and each cell's flat average
colour (0-255 scale), over the whole image and over its most detailed 10%.
Writes results/benchmark.md and assets/preview.png.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glass.core import detail_map, flat_fill, initial_seeds, lloyd, stained_glass
from glass.scenes import SCENES

ROOT = Path(__file__).parent


def fit(img, n, weighted, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    w = detail_map(img) if weighted else np.ones(img.shape[:2])
    _, labels = lloyd(initial_seeds(w, n, rng), w, iters)
    return flat_fill(img, labels, n), labels


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    imgs = {k: f() for k, f in SCENES.items()}
    lines = ["Mean colour error per pixel (0-255 scale) between the picture and its glass cells' flat colours, "
             "averaged over the three demo scenes.", "",
             "| Cells | Uniform: whole image | Weighted: whole image | Uniform: busiest 10% | Weighted: busiest 10% |",
             "| --- | --- | --- | --- | --- |"]
    for n in (200, 500, 1000, 2000):
        row = {}
        for weighted in (False, True):
            whole, busy = [], []
            for img in imgs.values():
                approx, _ = fit(img, n, weighted)
                err = np.abs(approx - img).mean(-1) * 255
                detail = detail_map(img)
                top = detail >= np.quantile(detail, 0.9)
                whole.append(err.mean())
                busy.append(err[top].mean())
            row[weighted] = (np.mean(whole), np.mean(busy))
        lines.append(f"| {n} | {row[False][0]:.1f} | {row[True][0]:.1f} | {row[False][1]:.1f} | {row[True][1]:.1f} |")
        print(lines[-1])
    lines += ["", "Lloyd iterations (600 weighted cells, bird scene): how quickly the cells settle", "",
              "| Iterations | Whole-image error |", "| --- | --- |"]
    for it in (0, 2, 5, 10, 20):
        approx, _ = fit(imgs["bird"], 600, True, iters=it)
        lines.append(f"| {it} | {np.abs(approx - imgs['bird']).mean() * 255:.1f} |")
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview(imgs["bird"])


def preview(img):
    font = ImageFont.load_default(size=15)
    panels = [(img, "original")]
    out_u, _ = stained_glass(img, 500, weighted=False, lead_width=2)
    out_w, _ = stained_glass(img, 500, weighted=True, lead_width=2)
    d = detail_map(img)
    panels += [(np.repeat(((d - d.min()) / np.ptp(d))[..., None], 3, -1), "detail map"),
               (out_u, "500 even cells"), (out_w, "500 cells, packed where the detail is")]
    s = img.shape[0]
    canvas = Image.new("RGB", (s * len(panels), s + 26), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (p, label) in enumerate(panels):
        canvas.paste(Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)), (i * s, 0))
        draw.text((i * s + 6, s + 5), label, fill=(180, 190, 210), font=font)
    canvas.save(ROOT / "assets" / "preview.png")


if __name__ == "__main__":
    main()
