"""Generate points from a trained model without opening the window.

    python -m tinydiff.export spiral --n 2000 --steps 20 --out spiral.csv

--steps 100 uses the full DDPM walk; fewer uses DDIM. Writes x,y rows (CSV),
or prints them if --out is omitted. --model loads any saved state dict.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

from .model import T, Denoiser, sample_ddim, sample_ddpm
from .shapes import SHAPES

ROOT = Path(__file__).resolve().parent.parent


def generate(model, n, steps=T, seed=0):
    if steps >= T:
        return sample_ddpm(model, n, seed=seed)
    return sample_ddim(model, n, steps=steps, seed=seed)


def load(path):
    model = Denoiser()
    model.load_state_dict(torch.load(path))
    return model.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate 2D points with a trained Tiny Diffusion model")
    ap.add_argument("shape", nargs="?", choices=list(SHAPES), default="spiral")
    ap.add_argument("--model", type=Path, help="state dict to load instead of models/<shape>.pt")
    ap.add_argument("--n", type=int, default=2000, help="number of points")
    ap.add_argument("--steps", type=int, default=T, help=f"sampling steps ({T} = full DDPM, fewer = DDIM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="CSV file to write (default: print to stdout)")
    args = ap.parse_args(argv)
    if not 1 <= args.steps <= T:
        ap.error(f"--steps must be between 1 and {T}")
    path = args.model or ROOT / "models" / f"{args.shape}.pt"
    if not path.exists():
        ap.error(f"no model at {path}; run python benchmark.py first")
    pts = generate(load(path), args.n, args.steps, args.seed).numpy()
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    try:
        w = csv.writer(out)
        w.writerow(["x", "y"])
        w.writerows((f"{x:.5f}", f"{y:.5f}") for x, y in pts)
    finally:
        if args.out:
            out.close()
            print(f"wrote {len(pts)} points to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
