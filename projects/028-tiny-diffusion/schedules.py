"""Linear vs. cosine noise schedule, on the easiest and the hardest shape.

Same network, same 5,000 training steps, same seeds; only the noise schedule
changes. Quality is MMD against fresh real points (lower is better), with
a second real sample as the floor. Writes results/schedules.md.
"""
from pathlib import Path

from tinydiff.model import mmd, sample_ddim, sample_ddpm, train
from tinydiff.shapes import sample

ROOT = Path(__file__).parent
SHAPES = ["spiral", "rings"]


def main():
    lines = ["# Noise schedules", "", "MMD x 1000 against 2,000 fresh real points (lower is better).", "",
             "| Shape | Real (floor) | Linear, DDPM 100 | Cosine, DDPM 100 | Linear, DDIM 20 | Cosine, DDIM 20 | Cosine, DDIM 20, no x0 clipping |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in SHAPES:
        ref = sample(name, 2000, seed=99)
        floor = mmd(sample(name, 2000, seed=7), ref)
        cells = {}
        for kind in ("linear", "cosine"):
            model, _ = train(sample(name, 20000), iters=5000, log=None, schedule_kind=kind)
            cells[kind, "ddpm"] = mmd(sample_ddpm(model, 2000, seed=1), ref)
            cells[kind, "ddim"] = mmd(sample_ddim(model, 2000, 20, seed=1), ref)
            cells[kind, "raw"] = mmd(sample_ddim(model, 2000, 20, seed=1, clip=None), ref)
            print(name, kind, {k: round(v * 1000, 2) for k, v in cells.items() if k[0] == kind}, flush=True)
        lines.append(f"| {name} | {floor * 1000:.1f} | {cells['linear', 'ddpm'] * 1000:.1f} | {cells['cosine', 'ddpm'] * 1000:.1f} | "
                     f"{cells['linear', 'ddim'] * 1000:.1f} | {cells['cosine', 'ddim'] * 1000:.1f} | {cells['cosine', 'raw'] * 1000:.1f} |")
    (ROOT / "results" / "schedules.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
