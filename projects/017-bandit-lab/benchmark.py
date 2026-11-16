"""Average regret of each strategy over many simulated sites.

Two worlds: fixed click rates, and rates that drift (tastes change). Writes
results/regret.md and results/regret.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandit.strategies import STRATEGIES, headlines, simulate

ROOT = Path(__file__).parent
RUNS, STEPS = 200, 5000
COLOURS = ["#8a93a6", "#5ab0ff", "#ffbe5a", "#7ee8c8", "#ff7a9a"]


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor="#101218")
    table = {}
    for ax, (world, drift) in zip(axes, (("fixed rates", 0.0), ("drifting rates", 0.004))):
        for cls, colour in zip(STRATEGIES, COLOURS):
            curves = np.array([simulate(cls, headlines(np.random.default_rng(r), 6), STEPS, r, drift) for r in range(RUNS)])
            mean = curves.mean(0)
            table[world, cls.name] = (mean[999], mean[-1])
            ax.plot(mean, color=colour, lw=2, label=cls.name)
            print(f"{world:<15} {cls.name:<22} regret@1000 {mean[999]:6.1f}  @5000 {mean[-1]:6.1f}")
        style(ax, world)
    axes[0].legend(facecolor="#181b24", edgecolor="#333a48", labelcolor="#e6e9f0")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "regret.png", dpi=110, facecolor=fig.get_facecolor())
    lines = ["| Strategy | Fixed: regret @1,000 | Fixed: @5,000 | Drifting: @1,000 | Drifting: @5,000 |",
             "| --- | --- | --- | --- | --- |"]
    for cls in STRATEGIES:
        f1, f5 = table["fixed rates", cls.name]
        d1, d5 = table["drifting rates", cls.name]
        lines.append(f"| {cls.name} | {f1:.1f} | {f5:.1f} | {d1:.1f} | {d5:.1f} |")
    (ROOT / "results" / "regret.md").write_text(
        f"Average clicks lost vs. always showing the best headline, {RUNS} simulated sites with 6 headlines "
        f"(click rates 2–15%).\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def style(ax, title):
    ax.set_facecolor("#101218")
    ax.set_title(title, color="#e6e9f0")
    ax.set_xlabel("visitors", color="#9aa4b8")
    ax.set_ylabel("clicks lost (regret)", color="#9aa4b8")
    ax.tick_params(colors="#9aa4b8")
    for s in ax.spines.values():
        s.set_color("#333a48")


if __name__ == "__main__":
    main()
