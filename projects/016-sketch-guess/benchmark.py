"""How early can it guess? Accuracy when only the first part of the ink has been drawn.

Writes results/early_guess.md and results/confusion.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sketch.doodles import CLASSES, hand_drawn, rasterise
from sketch.model import partial, train

ROOT = Path(__file__).parent
FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def main(per_class_test=60):
    (ROOT / "results").mkdir(exist_ok=True)
    rng = np.random.default_rng(123)
    tests = [(i, hand_drawn(c, rng)) for i, c in enumerate(CLASSES) for _ in range(per_class_test)]
    only_finished = train(partial_share=0.0)
    model = train(partial_share=0.4)
    base = {}
    for f in FRACTIONS:
        x = np.array([rasterise(partial(s, f)).ravel() for _, s in tests])
        base[f] = float((only_finished.predict(x) == np.array([i for i, _ in tests])).mean())
    acc = {}
    per_class = {}
    for f in FRACTIONS:
        x = np.array([rasterise(partial(s, f)).ravel() for _, s in tests])
        y = np.array([i for i, _ in tests])
        pred = model.predict(x)
        acc[f] = float((pred == y).mean())
        per_class[f] = [float((pred[y == i] == i).mean()) for i in range(len(CLASSES))]
        if f == 1.0:
            confusion(y, pred)
        print(f"{f:.0%} of the ink: {acc[f]:.1%}")
    head = "| Class | " + " | ".join(f"{f:.0%} drawn" for f in FRACTIONS) + " |"
    lines = [head, "| --- |" + " --- |" * len(FRACTIONS)]
    for i, c in enumerate(CLASSES):
        lines.append(f"| {c} | " + " | ".join(f"{per_class[f][i]:.0%}" for f in FRACTIONS) + " |")
    lines.append("| **all** | " + " | ".join(f"**{acc[f]:.0%}**" for f in FRACTIONS) + " |")
    lines.append("| *all, trained on finished drawings only* | " + " | ".join(f"*{base[f]:.0%}*" for f in FRACTIONS) + " |")
    (ROOT / "results" / "early_guess.md").write_text(
        f"{per_class_test} fresh doodles per class, never seen in training.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def confusion(y, pred):
    n = len(CLASSES)
    m = np.zeros((n, n))
    for a, b in zip(y, pred):
        m[a, b] += 1
    m /= m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(n), CLASSES, rotation=60)
    ax.set_yticks(range(n), CLASSES)
    ax.set_xlabel("guessed")
    ax.set_ylabel("actually drawn")
    for i in range(n):
        for j in range(n):
            if m[i, j] >= 0.01:
                ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if m[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "confusion.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
