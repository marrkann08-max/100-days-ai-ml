"""How much of a difference in the tables is just sampling luck?

Every table here generates from one noise seed. This loads the shipped models
and repeats the measurement over 10 sampling seeds (and 10 real reference
samples), reporting mean and standard deviation of MMD x 1000. No training, so
it runs in under a minute. Writes results/seeds.md.
"""
from pathlib import Path
from statistics import mean, stdev

import torch

from tinydiff.model import Denoiser, mmd, sample_ddim, sample_ddpm
from tinydiff.shapes import SHAPES, sample

ROOT = Path(__file__).parent
SEEDS = range(10)


def load(name):
    model = Denoiser()
    model.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt"))
    return model.eval()


def fmt(values):
    v = [x * 1000 for x in values]
    return f"{mean(v):.1f} ± {stdev(v):.1f}"


def main():
    lines = ["# Sampling-seed variability", "",
             "MMD x 1000 (mean ± standard deviation over 10 seeds; each seed draws new noise and a new real reference).", "",
             "| Shape | Real (floor) | DDPM 100 | DDIM 20 | DDIM 10 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name in SHAPES:
        model = load(name)
        cells = {"real": [], "ddpm": [], "ddim20": [], "ddim10": []}
        for s in SEEDS:
            ref = sample(name, 2000, seed=1000 + s)
            cells["real"].append(mmd(sample(name, 2000, seed=2000 + s), ref))
            cells["ddpm"].append(mmd(sample_ddpm(model, 2000, seed=s), ref))
            cells["ddim20"].append(mmd(sample_ddim(model, 2000, 20, seed=s), ref))
            cells["ddim10"].append(mmd(sample_ddim(model, 2000, 10, seed=s), ref))
        row = " | ".join(fmt(cells[k]) for k in ("real", "ddpm", "ddim20", "ddim10"))
        print(name, row, flush=True)
        lines.append(f"| {name} | {row} |")
    (ROOT / "results" / "seeds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
