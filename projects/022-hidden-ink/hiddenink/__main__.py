"""Hidden Ink command line.

    python -m hiddenink hide photo.png "meet at nine" out.png --password owl [--method match]
    python -m hiddenink reveal out.png --password owl
    python -m hiddenink check out.png          # how suspicious does this image look?
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .detect import chi_square_p, residual_features
from .stego import capacity, hide, reveal

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.uint8)


def main():
    ap = argparse.ArgumentParser(prog="hiddenink")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hide")
    h.add_argument("image")
    h.add_argument("message")
    h.add_argument("out")
    h.add_argument("--password", default="")
    h.add_argument("--method", choices=["replace", "match"], default="match")
    r = sub.add_parser("reveal")
    r.add_argument("image")
    r.add_argument("--password", default="")
    c = sub.add_parser("check")
    c.add_argument("image")
    a = ap.parse_args()

    if a.cmd == "hide":
        if not a.out.lower().endswith(".png"):
            raise SystemExit("save as .png: JPEG compression would destroy the hidden bits")
        img = load(a.image)
        out = hide(img, a.message, a.password, a.method)
        Image.fromarray(out).save(a.out)
        used = len(a.message.encode()) / capacity(img)
        print(f"hid {len(a.message.encode())} bytes ({used:.2%} of capacity) with '{a.method}'; "
              f"largest pixel change: {np.abs(out.astype(int) - img).max()}")
    elif a.cmd == "reveal":
        print(reveal(load(a.image), a.password))
    else:
        img = load(a.image)
        p = chi_square_p(img)
        print(f"chi-square test: p = {p:.3f}  ->  {'SUSPICIOUS (value pairs too even)' if p > 0.05 else 'looks natural'}")
        model_path = ROOT / "results" / "detector.npz"
        if model_path.exists():
            from .detect import Logistic
            m = np.load(model_path)
            det = Logistic()
            det.mu, det.sd, det.w, det.b = m["mu"], m["sd"], m["w"], float(m["b"])
            print(f"learned detector: {det.prob(residual_features(img))[0]:.0%} chance of a hidden message "
                  "(trained on half-capacity LSB replacement)")


main()
