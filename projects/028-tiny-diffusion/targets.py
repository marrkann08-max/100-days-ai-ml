"""Predict the noise, the clean point, or v? On the easiest and the hardest shape.

Same network, same linear schedule, same 5,000 training steps and seeds; only
what the network is trained to output changes (see TARGETS in tinydiff/model.py).
Quality is MMD against fresh real points (lower is better), with a second real
sample as the floor. Writes results/targets.md.
"""
from pathlib import Path

from tinydiff.model import TARGETS, mmd, sample_ddim, sample_ddpm, train
from tinydiff.shapes import sample

ROOT = Path(__file__).parent
SHAPES = ["spiral", "rings"]
NAMES = {"eps": "noise (eps)", "x0": "clean point (x0)", "v": "v"}


def main():
    lines = ["# Prediction targets", "", "MMD x 1000 against 2,000 fresh real points (lower is better). "
             "Linear schedule, 5,000 training steps, same seeds for every target.", "",
             "| Shape | Target | Real (floor) | DDPM 100 | DDIM 20 | DDIM 10 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name in SHAPES:
        ref = sample(name, 2000, seed=99)
        floor = mmd(sample(name, 2000, seed=7), ref)
        for kind in TARGETS:
            model, _ = train(sample(name, 20000), iters=5000, log=None, target=kind)
            cells = [mmd(sample_ddpm(model, 2000, seed=1), ref)] + \
                    [mmd(sample_ddim(model, 2000, steps, seed=1), ref) for steps in (20, 10)]
            print(name, kind, [round(c * 1000, 2) for c in cells], flush=True)
            lines.append(f"| {name} | {NAMES[kind]} | {floor * 1000:.1f} | " + " | ".join(f"{c * 1000:.1f}" for c in cells) + " |")
    (ROOT / "results" / "targets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
