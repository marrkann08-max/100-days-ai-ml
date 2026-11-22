"""How fragile is each creature? Nudge its rule and see if it still lives.

For every saved creature, mu and sigma are scaled by -12%..+12% on a 7 x 7
grid (everything else unchanged) and the creature is run for 300 steps with
the same fate tests as the search. Writes results/stability.md and
results/stability.png.
"""
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lenia.app import load_creatures
from lenia.search import Genome, evaluate

ROOT = Path(__file__).parent
SCALES = np.linspace(0.88, 1.12, 7)
FATES = {"died": 0, "spread": 1, "scattered": 2, "still": 3, "glider": 4}
COLOURS = ["#1b1f2a", "#8a3b3b", "#b07a3a", "#4a7bbd", "#7ee8a8"]


def main():
    creatures = load_creatures()
    fig, axes = plt.subplots(1, len(creatures), figsize=(3 * len(creatures), 3.3), facecolor="#101218")
    lines = ["# Stability of the discovered creatures", "",
             "mu and sigma each scaled from -12% to +12% (7 x 7 grid), 300 steps.", "",
             "| Creature | Still a glider | Still alive and compact | Died | Spread or scattered |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for ax, (name, rule, patch) in zip(axes, creatures):
        grid = np.zeros((len(SCALES), len(SCALES)), int)
        for i, sm in enumerate(SCALES):
            for j, ss in enumerate(SCALES):
                r = replace(rule, mu=rule.mu * sm, sigma=rule.sigma * ss)
                _, info = evaluate(Genome(r, patch))
                grid[i, j] = FATES[info["fate"]]
        n = grid.size
        lines.append(f"| {name} | {(grid == 4).sum() / n:.0%} | {(grid >= 3).sum() / n:.0%} | "
                     f"{(grid == 0).sum() / n:.0%} | {((grid == 1) | (grid == 2)).sum() / n:.0%} |")
        print(lines[-1], flush=True)
        ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(COLOURS), vmin=0, vmax=4, origin="lower")
        ax.set_title(name, color="#e6e9f0")
        ax.set_xticks([0, 3, 6], ["σ −12%", "σ", "+12%"], color="#9aa4b8", fontsize=8)
        ax.set_yticks([0, 3, 6], ["μ −12%", "μ", "+12%"], color="#9aa4b8", fontsize=8)
    handles = [matplotlib.patches.Patch(color=c, label=f) for f, c in zip(FATES, COLOURS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, facecolor="#181b24", labelcolor="#e6e9f0", edgecolor="#333a48")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(ROOT / "results" / "stability.png", dpi=100, facecolor=fig.get_facecolor())
    (ROOT / "results" / "stability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
