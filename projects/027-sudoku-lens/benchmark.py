"""End to end on synthetic phone photos: find, straighten, read, repair, solve.

Fonts used for the photos are never used to train the digit reader.
Writes results/benchmark.md and assets/preview.png.
"""
import warnings
from pathlib import Path

import cv2
import numpy as np

from sudoku.photo import TEST_FONTS, TRAIN_FONTS, digit_samples, photograph
from sudoku.reader import draw_solution, read, read_and_repair, train_model
from sudoku.solver import generate

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent


def main(n=60):
    (ROOT / "results").mkdir(exist_ok=True)
    model = train_model()
    rng = np.random.default_rng(7)
    xs, ys = digit_samples(TRAIN_FONTS, 60, rng)
    xt, yt = digit_samples(TEST_FONTS, 60, rng)
    lines = ["## Single digits (augmented crops, 600 per set)", "",
             "| Fonts | Accuracy |", "| --- | --- |",
             f"| the 10 training fonts (new samples) | {(model.predict(xs) == ys).mean():.1%} |",
             f"| 4 fonts never seen in training | {(model.predict(xt) == yt).mean():.1%} |", ""]
    lines += [f"## Whole photos ({n} puzzles per row, printed in the 4 unseen fonts)", "",
              "| Camera tilt | Grid found | Cells read right | Grid read perfectly | After sudoku-rule repair | Solved correctly |",
              "| --- | --- | --- | --- | --- | --- |"]
    for tilt in (0.05, 0.12, 0.2):
        found = cell_ok = raw_ok = rep_ok = solved = 0
        for i in range(n):
            puzzle, full = generate(1000 + i)
            photo, _ = photograph(puzzle, TEST_FONTS[i % 4], rng, tilt=tilt)
            g, _ = read(photo, model)
            if g is None:
                continue
            found += 1
            cell_ok += (g == puzzle).mean()
            raw_ok += (g == puzzle).all()
            g2, sol, _, _ = read_and_repair(photo, model)
            rep_ok += (g2 == puzzle).all()
            solved += sol is not None and (sol == full).all()
        lines.append(f"| ±{tilt:.0%} of the grid size per corner | {found / n:.0%} | {cell_ok / max(found, 1):.1%} "
                     f"| {raw_ok / n:.0%} | {rep_ok / n:.0%} | {solved / n:.0%} |")
        print(lines[-1], flush=True)
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview(model)


def preview(model):
    rng = np.random.default_rng(3)
    puzzle, full = generate(4242)
    photo, _ = photograph(puzzle, "bahnschrift.ttf", rng, tilt=0.12)
    g, sol, m, fixes = read_and_repair(photo, model)
    bgr = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    out = draw_solution(bgr, g, sol, m) if sol is not None else bgr
    cv2.imwrite(str(ROOT / "assets" / "preview.png"), np.hstack([bgr, out]))


if __name__ == "__main__":
    main()
