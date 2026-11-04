"""What do the discovered species have in common?

Compares each saved species' attraction matrix with 5,000 random matrices of
the same size (entries uniform in -1..1, which is where discovery starts) on
three numbers:
  pull       mean of all entries: overall attraction (+) or repulsion (-)
  self       mean of the diagonal: do particles like their own type?
  asymmetry  |M - M^T| / |M|: how one-sided the relationships are (chasing)
Each is reported as a percentile among the random matrices. Writes results/species_stats.md.
"""
from pathlib import Path

import numpy as np

from primordial.rules import Rules

HERE = Path(__file__).parent
SAMPLES = 5000


def stats(m):
    return m.mean(), np.diag(m).mean(), np.linalg.norm(m - m.T) / np.linalg.norm(m)


def main():
    species = [Rules.load(p) for p in sorted((HERE / "species").glob("*.json"))]
    rng = np.random.default_rng(0)
    baseline = {}
    rows = []
    for sp in species:
        n = sp.types
        if n not in baseline:
            baseline[n] = np.array([stats(rng.uniform(-1, 1, (n, n))) for _ in range(SAMPLES)])
        ref = baseline[n]
        values = stats(sp.matrix)
        pct = [(ref[:, i] < v).mean() * 100 for i, v in enumerate(values)]
        rows.append((sp.name, n, sp.score, values, pct))
    lines = ["# What the discovered species have in common", "",
             f"Each number's percentile among {SAMPLES:,} random matrices of the same size "
             "(50 = typical of a random start).", "",
             "| Species | Types | Score | Pull | Self-attraction | Asymmetry |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, n, score, v, p in rows:
        lines.append(f"| {name} | {n} | {score:.2f} | {v[0]:+.2f} (p{p[0]:.0f}) | {v[1]:+.2f} (p{p[1]:.0f}) | "
                     f"{v[2]:.2f} (p{p[2]:.0f}) |")
    med = np.median([r[4] for r in rows], axis=0)
    lines += ["", f"Median percentile across species: pull p{med[0]:.0f}, self-attraction p{med[1]:.0f}, "
                  f"asymmetry p{med[2]:.0f}."]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "species_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    main()
