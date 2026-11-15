"""Turn the page: does it still recognise a drawing that's rotated?

Training doodles are only tilted a little (about +-10 degrees). This measures
accuracy on fresh doodles rotated by larger angles, then checks whether the
"teach" feature (5 labelled examples, each copied 30 times with jitter) can
fix one rotation for one class. Writes results/rotation.md.
"""
from pathlib import Path

import numpy as np

from sketch.doodles import CLASSES, hand_drawn, rasterise
from sketch.model import teach, train

ROOT = Path(__file__).parent
ANGLES = [0, 15, 30, 45, 90, 180]
PER_CLASS = 40


def rotate(stroke_list, degrees):
    pts = np.vstack(stroke_list)
    centre = (pts.min(0) + pts.max(0)) / 2
    a = np.radians(degrees)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return [(s - centre) @ m.T + centre for s in stroke_list]


def accuracy(model, drawings):
    x = np.array([rasterise(s).ravel() for _, s in drawings])
    y = np.array([i for i, _ in drawings])
    return float((model.predict(x) == y).mean())


def main():
    model = train()
    rng = np.random.default_rng(7)
    fresh = [(i, hand_drawn(c, rng)) for i, c in enumerate(CLASSES) for _ in range(PER_CLASS)]
    rows = [(a, accuracy(model, [(i, rotate(s, a)) for i, s in fresh])) for a in ANGLES]
    for a, acc in rows:
        print(f"{a:>3} deg  {acc:.1%}")

    # Teach it upside-down houses with 5 examples and see what that costs elsewhere.
    house = CLASSES.index("house")
    upside = [(house, rotate(s, 180)) for i, s in fresh if i == house]
    teach_rng = np.random.default_rng(1)
    before_house = accuracy(model, upside[5:])
    before_all = accuracy(model, fresh)
    for _, s in upside[:5]:
        teach(model, s, "house", seed=int(teach_rng.integers(1 << 30)))
    after_house = accuracy(model, upside[5:])
    after_all = accuracy(model, fresh)
    lines = ["# Rotation", "", f"{PER_CLASS} fresh doodles per class, rotated about their centre.", "",
             "| Rotation | Accuracy |", "| ---: | ---: |"]
    lines += [f"| {a}° | {acc:.0%} |" for a, acc in rows]
    lines += ["", "Teaching 5 upside-down houses (the in-app Tab key), then testing on 35 other upside-down houses:", "",
              "| | Upside-down houses | All upright doodles |", "| --- | ---: | ---: |",
              f"| before | {before_house:.0%} | {before_all:.0%} |",
              f"| after teaching 5 | {after_house:.0%} | {after_all:.0%} |"]
    (ROOT / "results" / "rotation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-4:]))


if __name__ == "__main__":
    main()
