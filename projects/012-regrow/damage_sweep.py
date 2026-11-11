"""How big a wound can the flower heal?

Grows the flower for 150 steps, cuts a hole of radius r at the centre, lets it
heal for 150 steps, and records the error against the target. Every radius is
repeated over 8 random seeds, because cell updates are random. Writes
results/damage_sweep.md.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from regrow.model import CellularAutomaton, damage_circle, seed
from regrow.targets import SIZE, TARGETS

ROOT = Path(__file__).parent
RADII = [0, 2, 4, 6, 8, 10, 12, 14]
SEEDS = 8
GROW, HEAL = 150, 150
HEALED = 0.01           # an error below this looks like the intact flower


def mse(x, target):
    return ((x[:, :4].clamp(0, 1).permute(0, 2, 3, 1).numpy() - target) ** 2).mean(axis=(1, 2, 3))


def main(name="flower"):
    ca = CellularAutomaton()
    ca.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt"))
    target = TARGETS[name]()
    rows = []
    with torch.no_grad():
        for r in RADII:
            torch.manual_seed(r)
            x = ca(seed(SEEDS, SIZE), GROW)
            if r:
                x = damage_circle(x, SIZE // 2, SIZE // 2, r)
            hurt = mse(x, target)
            x = ca(x, HEAL)
            after = mse(x, target)
            rows.append((r, hurt.mean(), after.mean(), after.std(), int((after < HEALED).sum())))
            print(f"r={r:2d}  after cut {hurt.mean():.4f}  healed {after.mean():.4f}  ({rows[-1][4]}/{SEEDS})")
    lines = [f"# Damage sweep ({name})", "",
             f"Grown {GROW} steps, a hole of radius r cut at the centre, then {HEAL} steps to heal. "
             f"{SEEDS} runs per radius; the grid is {SIZE} x {SIZE}.", "",
             "| Hole radius | Error right after the cut | Error after healing | Runs healed (< 0.01) |",
             "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {r} | {h:.4f} | {a:.4f} ± {s:.4f} | {k}/{SEEDS} |" for r, h, a, s, k in rows]
    (ROOT / "results" / "damage_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
