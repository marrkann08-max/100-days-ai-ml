"""Search for periodic three-body orbits, check how stable they are, and save them.

Writes orbits/found.json (loaded by the app), results/benchmark.md and assets/preview.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gravity.physics import energy, simulate
from gravity.search import DT, MASS, find_orbits, initial_state, return_error, stability

ROOT = Path(__file__).parent


def main():
    for d in ("orbits", "results", "assets"):
        (ROOT / d).mkdir(exist_ok=True)
    found = find_orbits(n_starts=4, seed=1)
    rows, saved = [], []
    for err, (x, vx, vy, period) in found:
        pos, vel = initial_state(x, vx, vy)
        e = energy(pos, vel, MASS)
        invariant = period / x ** 1.5                   # same orbit at another size has the same value
        stable = stability((x, vx, vy, period))
        rows.append((x, vx, vy, period, err, e, invariant, stable))
        saved.append({"x": x, "vx": vx, "vy": vy, "period": period, "return_error": err})
    (ROOT / "orbits" / "found.json").write_text(json.dumps(saved, indent=2))
    lines = ["Each row is one search (cross-entropy method, then Nelder-Mead), from a different random start.", "",
             "| x | vx | vy | Period T | Return error | Energy | T / x^1.5 | Stays within 0.1 after a 1e-4 kick for |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for x, vx, vy, t, err, e, inv, st in rows:
        lines.append(f"| {x:.5f} | {vx:.5f} | {vy:.5f} | {t:.4f} | {err:.1e} | {e:.4f} | {inv:.4f} | {st:.1f} periods |")
    (ROOT / "results" / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(saved[0])


def plot(o):
    pos, vel = initial_state(o["x"], o["vx"], o["vy"])
    p, _ = simulate(pos, vel, MASS, DT, int(o["period"] / DT), every=4)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), facecolor="#0b0d14")
    colours = ["#ffbe5a", "#7ee8c8", "#ff7a9a"]
    for k, ax in enumerate(axes):
        ax.set_facecolor("#0b0d14")
        upto = int(len(p) * (k + 1) / 4)
        for b in range(3):
            ax.plot(p[:, b, 0], p[:, b, 1], color="#2a3142", lw=1)
            ax.plot(p[:upto, b, 0], p[:upto, b, 1], color=colours[b], lw=2)
            ax.scatter(*p[upto - 1, b], color=colours[b], s=60, zorder=3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"t = {(k + 1) / 4:.2f} T", color="#c8d0e0")
    fig.suptitle(f"Found by search: three equal masses chasing each other on one figure-eight (T = {o['period']:.3f})",
                 color="#e6e9f0")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "preview.png", dpi=100, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
