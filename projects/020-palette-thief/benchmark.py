"""Lab vs. RGB clustering, and k-means++ vs. random starts. Writes results/ and assets/preview.png."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from palette.core import delta_e, kmeans, palette, posterise, rgb_to_lab, sample_pixels, transfer
from palette.scenes import SCENES

ROOT = Path(__file__).parent


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    imgs = {k: f() for k, f in SCENES.items()}
    lines = ["Mean perceptual error (ΔE, lower = closer to the original) after repainting each scene with its own k-colour palette.",
             "A ΔE of about 2.3 is the smallest difference most people can notice.", "",
             "| Colours | Clustered in RGB | Clustered in Lab |", "| --- | --- | --- |"]
    for k in (4, 6, 8, 12):
        rgb = np.mean([delta_e(posterise(im, palette(im, k, "rgb")[0]), im) for im in imgs.values()])
        lab = np.mean([delta_e(posterise(im, palette(im, k, "lab")[0]), im) for im in imgs.values()])
        lines.append(f"| {k} | {rgb:.2f} | {lab:.2f} |")
        print(k, round(rgb, 2), round(lab, 2))
    lines += ["", "k-means++ vs. random starting centres (6 colours, Lab, 20 seeds per scene):", "",
              "| Start | Mean inertia | Worst inertia |", "| --- | --- | --- |"]
    for init in ("random", "++"):
        vals = []
        for im in imgs.values():
            x = rgb_to_lab(sample_pixels(im))
            base = min(kmeans(x, 6, seed=s, init="++")[2] for s in range(20))
            vals += [kmeans(x, 6, seed=s, init=init)[2] / base for s in range(20)]
        lines.append(f"| {'k-means++' if init == '++' else 'random'} | {np.mean(vals):.3f}× best | {np.max(vals):.3f}× best |")
        print(init, np.mean(vals), np.max(vals))
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview(imgs)


def preview(imgs):
    names = list(imgs)
    tw, th = 240, 160
    font = ImageFont.load_default(size=14)
    out = Image.new("RGB", (tw * 4, (th + 44) * 3), (16, 18, 24))
    d = ImageDraw.Draw(out)
    for r, src in enumerate(names):
        colours, share = palette(imgs[src], 6)
        y = r * (th + 44)
        out.paste(Image.fromarray((imgs[src] * 255).astype(np.uint8)).resize((tw, th)), (0, y))
        x = 0
        for c, sh in zip(colours, share):
            w = int(sh * tw)
            d.rectangle([x, y + th + 4, x + w, y + th + 20], fill=tuple(int(v * 255) for v in c))
            x += w
        d.text((4, y + th + 24), f"{src}: palette", fill=(180, 190, 210), font=font)
        for c, tgt in enumerate(n for n in names if n != src):
            img = transfer(imgs[tgt], colours)
            out.paste(Image.fromarray((img * 255).astype(np.uint8)).resize((tw, th)), (tw * (c + 1), y))
            d.text((tw * (c + 1) + 4, y + th + 24), f"{tgt} in {src} colours", fill=(255, 200, 120), font=font)
        img = posterise(imgs[src], colours)
        out.paste(Image.fromarray((img * 255).astype(np.uint8)).resize((tw, th)), (tw * 3, y))
        d.text((tw * 3 + 4, y + th + 24), f"{src}, 6 colours only", fill=(180, 190, 210), font=font)
    out.save(ROOT / "assets" / "preview.png")


if __name__ == "__main__":
    main()
