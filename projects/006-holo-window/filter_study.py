"""Jitter vs. lag: is the One Euro filter tuned well?

A synthetic 20 s head path at 30 fps: sitting still, slow sways, and quick
leans. Noise matches accuracy.py at 60 cm with 1 px landmark noise (about
0.2 cm sideways, 1.4 cm in depth). For each filter:
  jitter = RMS wobble of the output while the head is still
  lag    = RMS error while the head is moving fast
Writes results/filter_study.md.
"""
from pathlib import Path

import numpy as np

from holo_window.geometry import OneEuro

FPS, SECONDS = 30, 20
NOISE = np.array([0.2, 0.2, 1.4])


def head_path():
    t = np.arange(FPS * SECONDS) / FPS
    x = np.zeros_like(t)
    z = np.full_like(t, 60.0)
    sway = (t >= 4) & (t < 10)
    x[sway] = 6 * np.sin(2 * np.pi * 0.3 * (t[sway] - 4))
    for start, size in ((12, 15), (15, -15), (17, 10)):          # quick leans: 15 cm in 0.3 s
        ramp = np.clip((t - start) / 0.3, 0, 1)
        x += size * ramp
    z += 10 * np.clip((t - 13) / 0.4, 0, 1) - 10 * np.clip((t - 18) / 0.4, 0, 1)
    true = np.column_stack([x, np.zeros_like(t), z])
    speed = np.linalg.norm(np.gradient(true, 1 / FPS, axis=0), axis=1)
    return t, true, speed


def ema(alpha):
    state = {}

    def f(v, _t):
        state["v"] = v if "v" not in state else alpha * v + (1 - alpha) * state["v"]
        return state["v"]
    return f


def evaluate(make, t, true, speed, seeds=10):
    jit, lag = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        noisy = true + rng.normal(0, 1, true.shape) * NOISE
        f = make()
        out = np.array([f(v, ti) for v, ti in zip(noisy, t)])
        err = out - true
        still = (speed < 0.5) & (t > 1)
        fast = speed > 20
        jit.append(np.sqrt((err[still] ** 2).sum(axis=1).mean()))
        lag.append(np.sqrt((err[fast] ** 2).sum(axis=1).mean()))
    return np.mean(jit), np.mean(lag)


FILTERS = {
    "no filter": lambda: (lambda v, _t: v),
    "moving average, alpha 0.3": lambda: ema(0.3),
    "moving average, alpha 0.1": lambda: ema(0.1),
    "One Euro, min_cutoff 0.8, beta 0.08 (app default)": lambda: OneEuro(.8, .08),
    "One Euro, min_cutoff 0.3, beta 0.08": lambda: OneEuro(.3, .08),
    "One Euro, min_cutoff 0.8, beta 0.3": lambda: OneEuro(.8, .3),
    "One Euro, min_cutoff 0.3, beta 0.3": lambda: OneEuro(.3, .3),
}


def main():
    t, true, speed = head_path()
    rows = [(name, *evaluate(make, t, true, speed)) for name, make in FILTERS.items()]
    lines = ["# Filter study", "",
             "Synthetic 20 s head path at 30 fps (still, slow sway, 15 cm leans in 0.3 s), "
             "noise of a 1 px landmark error at 60 cm, 10 runs.", "",
             "| Filter | Jitter when still | Error while moving fast |", "| --- | ---: | ---: |"]
    lines += [f"| {n} | {j:.2f} cm | {l:.2f} cm |" for n, j, l in rows]
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "filter_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-len(rows):]))


if __name__ == "__main__":
    main()
