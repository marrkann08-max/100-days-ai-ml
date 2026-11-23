"""Why leapfrog? Three integrators on the figure-eight, compared over 50 periods.

  Euler      - x += v dt, v += a dt          (1st order)
  RK4        - classic Runge-Kutta            (4th order, very accurate per step)
  Leapfrog   - velocity Verlet, used by the app (2nd order, symplectic)

Reports the relative energy error after 50 periods and how far the bodies end
up from where they started (the orbit is periodic, so ideally zero).
Writes results/integrators.md.
"""
import json
from pathlib import Path

import numpy as np

from gravity.physics import accelerations, energy
from gravity.physics import step as leapfrog_step
from gravity.search import MASS, initial_state

ROOT = Path(__file__).parent
PERIODS = 50
DTS = [0.01, 0.002]


def euler_step(pos, vel, mass, dt):
    a = accelerations(pos, mass)
    return pos + dt * vel, vel + dt * a


def rk4_step(pos, vel, mass, dt):
    def f(p, v):
        return v, accelerations(p, mass)
    k1p, k1v = f(pos, vel)
    k2p, k2v = f(pos + dt / 2 * k1p, vel + dt / 2 * k1v)
    k3p, k3v = f(pos + dt / 2 * k2p, vel + dt / 2 * k2v)
    k4p, k4v = f(pos + dt * k3p, vel + dt * k3v)
    return (pos + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p),
            vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


METHODS = {"Euler": (euler_step, 1), "Leapfrog (app)": (leapfrog_step, 2), "RK4": (rk4_step, 4)}


def run(stepper, orbit, dt):
    pos, vel = initial_state(orbit["x"], orbit["vx"], orbit["vy"])
    mass = MASS
    e0, p0 = energy(pos, vel, mass), pos.copy()
    steps = int(round(PERIODS * orbit["period"] / dt))
    worst = 0.0
    for i in range(steps):
        pos, vel = stepper(pos, vel, mass, dt)
        if i % 50 == 0:
            worst = max(worst, abs(energy(pos, vel, mass) - e0) / abs(e0))
    return worst, abs(energy(pos, vel, mass) - e0) / abs(e0), float(np.linalg.norm(pos - p0, axis=1).max())


def main():
    orbit = json.loads((ROOT / "orbits" / "found.json").read_text())[0]
    lines = ["# Integrators", "", f"Figure-eight orbit (period {orbit['period']}), {PERIODS} periods.", "",
             "| Method | Force evaluations per step | dt | Worst energy error | Energy error at the end | Drift from start |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for dt in DTS:
        for name, (stepper, evals) in METHODS.items():
            worst, end, drift = run(stepper, orbit, dt)
            lines.append(f"| {name} | {evals} | {dt} | {worst:.1e} | {end:.1e} | {drift:.3f} |")
            print(lines[-1], flush=True)
    (ROOT / "results" / "integrators.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
