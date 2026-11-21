"""Hider vs. detector: AUC of each detector for each hiding method and payload size.

Writes results/benchmark.md, results/detector.npz (used by `check`) and assets/preview.png.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hiddenink.detect import Logistic, auc, chi_square_p, residual_features
from hiddenink.images import photo, random_message
from hiddenink.stego import capacity, hide

ROOT = Path(__file__).parent
PAYLOADS = [1.0, 0.5, 0.2, 0.05]


def dataset(ids, method, frac, rng):
    clean, stego = [], []
    for i in ids:
        im = photo(i)
        clean.append(im)
        stego.append(hide(im, random_message(rng, int(capacity(im) * frac)), "k", method, seed=i))
    return clean, stego


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lines = ["AUC: the chance a detector scores a random stego image above a random clean one. 0.5 = guessing, 1.0 = perfect.",
             "Detectors are trained on 300 image pairs and tested on 150 different pairs, for each setting.", "",
             "| Hiding method | Payload (of capacity) | Chi-square test | Learned detector |", "| --- | --- | --- | --- |"]
    for method in ("replace", "match"):
        for frac in PAYLOADS:
            tc, ts = dataset(range(300), method, frac, rng)
            x = np.array([residual_features(i) for i in tc + ts])
            y = np.array([0] * len(tc) + [1] * len(ts))
            model = Logistic().fit(x, y)
            if method == "replace" and frac == 0.5:
                np.savez(ROOT / "results" / "detector.npz", mu=model.mu, sd=model.sd, w=model.w, b=model.b)
            vc, vs = dataset(range(2000, 2150), method, frac, rng)
            chi = auc([chi_square_p(i) for i in vc], [chi_square_p(i) for i in vs])
            learned = auc(model.prob(np.array([residual_features(i) for i in vc])),
                          model.prob(np.array([residual_features(i) for i in vs])))
            lines.append(f"| {method} | {frac:.0%} | {chi:.2f} | {learned:.2f} |")
            print(method, frac, round(chi, 3), round(learned, 3))
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview()


def preview():
    im = photo(7, size=256)
    msg = ("The quick brown fox jumps over the lazy dog. " * 400)[: capacity(im) // 2].encode()
    st = hide(im, msg, "owl", "replace")
    diff = (st.astype(int) != im.astype(int)).any(-1)
    lsb_clean = ((im[..., 1] & 1) * 255).astype(np.uint8)
    lsb_stego = ((st[..., 1] & 1) * 255).astype(np.uint8)
    tiles = [(im, "original"), (st, f"with {len(msg) // 1024} KB hidden"), (np.repeat((diff * 255).astype(np.uint8)[..., None], 3, -1), "pixels that changed"),
             (np.repeat(lsb_clean[..., None], 3, -1), "last bits, original"), (np.repeat(lsb_stego[..., None], 3, -1), "last bits, with message")]
    font = ImageFont.load_default(size=15)
    out = Image.new("RGB", (256 * len(tiles), 256 + 26), (16, 18, 24))
    d = ImageDraw.Draw(out)
    for i, (t, label) in enumerate(tiles):
        out.paste(Image.fromarray(t), (i * 256, 0))
        d.text((i * 256 + 6, 262), label, fill=(180, 190, 210), font=font)
    out.save(ROOT / "assets" / "preview.png")


if __name__ == "__main__":
    main()
