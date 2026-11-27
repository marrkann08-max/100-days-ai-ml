"""Train one model per shape, measure sample quality vs. sampling steps, draw the denoising.

Quality = MMD between 2,000 generated points and 2,000 fresh real points (lower
is better), compared with two references: another real sample (the floor) and
pure Gaussian noise (the ceiling). Writes models/*.pt, results/benchmark.md and
assets/preview.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from tinydiff.model import mmd, sample_ddim, sample_ddpm, train
from tinydiff.shapes import SHAPES, sample

ROOT = Path(__file__).parent


def main():
    for d in ("models", "results", "assets"):
        (ROOT / d).mkdir(exist_ok=True)
    rows, snaps_all = [], {}
    for name in SHAPES:
        print("==", name, flush=True)
        plain, _ = train(sample(name, 20000), iters=5000, log_every=2500, fourier=False)
        model, _ = train(sample(name, 20000), iters=5000, log_every=2500)
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")
        ref = sample(name, 2000, seed=99)
        ddpm, snaps = sample_ddpm(model, 2000, seed=1, keep_every=25)
        snaps_all[name] = snaps
        row = {"real": mmd(sample(name, 2000, seed=7), ref), "plain MLP, DDPM 100": mmd(sample_ddpm(plain, 2000, seed=1), ref),
               "DDPM 100": mmd(ddpm, ref)}
        for steps in (50, 20, 10, 5):
            row[f"DDIM {steps}"] = mmd(sample_ddim(model, 2000, steps, seed=1), ref)
        row["noise"] = mmd(torch.randn(2000, 2), ref)
        rows.append((name, row))
        print({k: round(v, 4) for k, v in row.items()})
    cols = list(rows[0][1])
    lines = ["MMD x 1000 between 2,000 generated points and 2,000 real ones (lower = closer). "
             "'real' compares two real samples (the best possible); 'noise' is pure Gaussian noise. "
             "Columns after 'plain MLP' use the model with Fourier input features.", "",
             "| Shape | " + " | ".join(cols) + " |", "| --- |" + " --- |" * len(cols)]
    for name, row in rows:
        lines.append(f"| {name} | " + " | ".join(f"{1000 * row[c]:.1f}" for c in cols) + " |")
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(snaps_all)


def figure(snaps_all):
    names = list(snaps_all)
    cols = [0, 1, 2, 3, 4]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(12, 2.5 * len(names)), facecolor="#0b0d14")
    labels = ["t = 100 (noise)", "t = 75", "t = 50", "t = 25", "t = 0 (done)"]
    for r, name in enumerate(names):
        for c, k in enumerate(cols):
            ax = axes[r, c]
            pts = snaps_all[name][k].numpy()
            ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color="#7ee8c8" if k == 4 else "#5ab0ff", alpha=0.6, lw=0)
            ax.set_xlim(-2.4, 2.4)
            ax.set_ylim(-2.4, 2.4)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#0b0d14")
            for s in ax.spines.values():
                s.set_color("#222837")
            if r == 0:
                ax.set_title(labels[c], color="#c8d0e0", fontsize=10)
            if c == 0:
                ax.set_ylabel(name, color="#c8d0e0")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "preview.png", dpi=90, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
