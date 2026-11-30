"""Draw assets/preview.png: four word neighbourhoods and two analogies from the trained vectors."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wordatlas.vectors import Vectors

ROOT = Path(__file__).parent
BG, INK, BLUE, GOLD, MUTED = "#0b0d14", "#c8d0e0", "#5ab0ff", "#ffc878", "#7a8499"


def pca2(m):
    c = m - m.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[:2].T


def style(ax, title):
    ax.set_facecolor(BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#222837")
    ax.set_title(title, color=INK, fontsize=11)


def neighbourhood(ax, v, word, n=12):
    near = v.nearest(word, n)
    names = [word] + [w for w, _ in near]
    xy = pca2(v.unit[[v.index[w] for w in names]])
    for (w, s), p in zip(near, xy[1:]):
        ax.plot([xy[0, 0], p[0]], [xy[0, 1], p[1]], color="#2a3a5c", lw=0.8 + 2 * s, zorder=1)
        ax.scatter(*p, s=14, color=BLUE, zorder=2)
        ax.annotate(w, p, xytext=(4, 2), textcoords="offset points", color=INK, fontsize=8)
    ax.scatter(*xy[0], s=40, color=GOLD, zorder=3)
    ax.annotate(word, xy[0], xytext=(4, 2), textcoords="offset points", color=GOLD, fontsize=10, weight="bold")
    style(ax, f"nearest to '{word}'")


def analogy(ax, v, a, b, c):
    d = v.analogy(a, b, c, 1)[0][0]
    names = [a, b, c, d]
    xy = pca2(v.unit[[v.index[w] for w in names]])
    for (i, j) in ((0, 1), (2, 3)):
        ax.annotate("", xy[j], xy[i], arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
    for (i, j) in ((0, 2), (1, 3)):
        ax.plot(*zip(xy[i], xy[j]), color="#2a3a5c", lw=1, ls="--")
    for k, (w, p) in enumerate(zip(names, xy)):
        ax.scatter(*p, s=30, color=GOLD if k == 3 else BLUE, zorder=3)
        ax.annotate(w, p, xytext=(5, 3), textcoords="offset points", color=GOLD if k == 3 else INK, fontsize=10)
    pad = np.ptp(xy, 0).max() * 0.25
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad * 2)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    style(ax, f"{a} : {b} = {c} : {d}")


def main(words=("france", "computer", "beethoven", "running"), analogies=(("france", "paris", "japan"),
                                                                            ("good", "better", "bad"))):
    v = Vectors.load(ROOT / "models" / "sgns.npz")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor=BG)
    for ax, w in zip([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]], words):
        neighbourhood(ax, v, w)
    analogy(axes[0, 2], v, *analogies[0])
    analogy(axes[1, 2], v, *analogies[1])
    fig.tight_layout()
    (ROOT / "assets").mkdir(exist_ok=True)
    fig.savefig(ROOT / "assets" / "preview.png", dpi=90, facecolor=BG)


if __name__ == "__main__":
    main()
